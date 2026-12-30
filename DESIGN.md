# meshloop design

One idea carries the whole SDK:

> **A run is an append-only log of events. Everything else is computed from the log.**

The messages sent to the model, the cost, the stop reason, and where to resume after a crash are all
functions of that list. Every design decision below follows from it.

Most guarantees in this document name their proof: a row of [PROOFS.md](PROOFS.md), which
`scripts/proofs.py` writes from the tests that back it. The last section,
[Guarantees and their proofs](#guarantees-and-their-proofs), lists every proof row, and names the
guarantees that have no proof row yet.

## The log

Twenty-three event types (`src/meshloop/events.py`), stored as numbered records
`{"v": 1, "seq": n, "at": <unix seconds>, "event": {...}}`:

| Event | Written when | Why it exists |
|---|---|---|
| `run_started` | first, once | the input, the model, the system prompt, a fingerprint of the configuration, a random nonce, and the limits the run runs under (`max_turns`, `budget_usd`, `loop_limit`, `max_context_tokens`, `max_tool_calls`) |
| `model_requested` | before each model call is sent | the call's worst-case cost (`reserved_usd`) and a random `attempt_id`: a call whose reply is lost still counts, the breaker can count attempts, and two drivers that reach the same call write different records, so the second write conflicts before its request is sent |
| `model_responded` | after each model call that got a reply | the reply, tokens, cost, latency, prefix hash, cache safety, and the attempts the provider lost before the reply (`lost_attempts`) |
| `model_failed` | a model call failed after the provider's own retries | the error, the status, `retryable`, `lost_attempts`, and `too_long` (the server says the request does not fit); a retryable failure leaves the run open (`provider_unavailable`) |
| `compaction_requested` | before a call that asks for a summary is sent | the same as `model_requested`, and which turns the summary will stand for (`through_turn`) |
| `context_compacted` | the summary is there | the summary, the side effects those turns did (`actions`, from the log), and the call's cost: every later request is built from it |
| `compaction_failed` | the summary call failed, or its reply was not usable | as `model_failed`, and for a reply that came and was not usable (`replied`) its tokens and cost; the run goes on without the summary if it can |
| `tool_started` | right before a side-effecting tool runs, once per attempt | an intent record: a crash after this leaves a trace. Its random `attempt_id` makes two drivers' starts differ, so the journal refuses the second before its tool runs |
| `tool_reserved` | right before a read-only call runs whose tool says the most it can cost (`max_cost_usd=`); a side effect has the amount in its `tool_started` | that amount (`reserved_usd`) and a random `attempt_id`: a call that a crash cuts off still counts for it |
| `tool_finished` | after each tool call, or when a person reports what a cut-off call did | exactly the text the model will read, or an error kind; `stop` when the tool returned `StopRun` |
| `tool_output_stored` | right before the `tool_finished` of a result too long to show whole (`offload_over_chars`) | the whole text and its handle; `tool_finished` then holds a preview, and `read_result` pages the text back |
| `approval_requested` | a call needs a person's decision | the question, once per call |
| `approval_decided` | a person (or the `approve` callback) decided | lives in this run's log only; `note` and `retry` say why not, `by` says who |
| `outcome_requested` | a cut-off side effect needs a person to say what it did | the question, once per call; its `note` says why, when the pause alone does not |
| `cancel_requested` | a cancel arrives while a step works, or while a cut-off call waits for a person ([A cancel](#a-cancel)) | the run starts nothing new, and ends `cancelled` once no call is cut off, whoever continues it |
| `run_paused` | last, each time the run stops to wait for a person | the calls it waits for, and whether for a decision or for an outcome |
| `stop_requested` | a `before_tool` hook returned `StopRun` | the run ends with this reason, whoever continues it |
| `answer_rejected` | an answer did not match `output_type` and may be tried again (`output_retries`) | the message the model reads next, so a resume sends the same one |
| `limits_raised` | the caller raised limits of the run (`raise_limits=`) | the new limits, which hold from here on, and for an agent's run whether its caller gave them (`by_parent`, `share_usd`). The one event that may follow `run_finished` |
| `run_resumed` | another `arun` goes on with a reply that still has calls without a result, right before the first thing it stores | what one process did, and where the next one went on: a reader sees it, and a replay runs each part by itself. A random `attempt_id` keeps two writers apart. Not written where the log says it already: after `run_paused` or a recovery scan's `run_picked_up`, and where `limits_raised` opens a run that had ended. An `arun` that stores nothing writes none, so polling a waiting run does not fill its log |
| `run_finished` | last | the stop reason. A finished run is not continued, unless a limit ended it and the caller raises that limit |

`seq` numbers a run's events from 0 with no gaps. Writing the event already stored at a `seq` again is a
no-op, so a retried write is safe. A different event at a taken `seq` means two writers raced, and the
journal raises `LogError`. `v` is the schema version: a log from a newer version is refused, never misread.

The fold (`RunState.apply`) also refuses a log that no run could have written, with `LogError`. That is
a log that does not start with `run_started`, or has a second one; anything after `run_finished` but
a `limits_raised` that raises the limit that ended the run; a `limits_raised` that raises nothing; a
`run_paused` for a call that waits for nothing; a second `stop_requested`; an `answer_rejected` for a
reply that asked for tools; a
model request or reply for the wrong turn, or one while tool calls still wait for results; a reply
with a tool call that has no id, uses one id twice, or reuses an id from an earlier turn (the agent
renames such ids before it stores a reply, since results, approvals and reports are keyed by call
id); a `model_failed` with no model request open; a result, approval or outcome request for a call
the current turn did not ask for, and an outcome request for a call that never started; a
`tool_started` under a key this run does not give that call, or naming another tool; a stored output
under a handle this run does not give that call, or any event but its result after one; a second
result or decision for one call; and a call started again after a person was asked about it.
Such a log was edited or written by something else, and continuing it could repeat or skip work.

The agent holds its own writes to the same rule: each event is checked against the log before it is
written. One that cannot follow, which only a bug in meshloop can produce, raises `LogError` and is
not stored, so a log the agent wrote can always be read back and continued. Proof: "a log no run
could have written is refused, and the agent never writes one".

Data from the model never makes the fold raise: arguments that do not parse (bad JSON, a
5,000-digit number, nesting too deep to recurse) are still a tool call, and the tool reports the
problem to the model.

## The loop

The loop asks one question again and again: *given the log, what happens next?*

```
decide(state) -> CallModel | RunTools | AskApproval | AwaitOutcome | SendBack | Finish
```

`decide` is pure: it reads the state and the Agent's fixed settings, nothing else (`agent.py`,
`Agent._decide`). Only two steps touch the outside world, the model call and the tool calls. Each is
written down before it acts (`model_requested` before a request is sent, `tool_started` before a side
effect runs) and ends by appending its result. Proof: "no model call is sent before the log has
stored its request".

`RunState.apply` (`state.py`) is the only code that turns events into state, and it runs both when a log
is loaded and after every new event. So a resumed run and a run that never stopped are in the same
state by construction: there is no separate replay mode.

The loop's own time grows with the length of the run, since each turn builds and compares the whole
request again. Measured once (2026-12-29, Apple M4 Pro, Python 3.14, one read-only tool whose results
have 200 characters, a journal in memory): 1.6 ms of processor time a turn in a run of 100 turns, 2.9
ms in one of 400, and 6.9 ms in one of 1,200. A model call takes far longer, so nothing is done about
it.

### The decision order

`decide` checks, in this order:

1. The model declined (a refusal) or the provider's content filter stopped the reply: stop with
   `refused`. Nothing in the reply runs, its tool calls included.
   - Just after it comes `send_back` (1b in the code): the reply is an answer that does not match
     `output_type`, `output_retries` is not used up, and the run may ask the model again. The
     model is told what is wrong. An answer that was cut off or is empty is not sent back, and
     neither is one that meets a stop of steps 5 to 7c or the last of `max_turns`: it ends the
     run at step 2, and its text is kept.
2. The reply is a final answer: stop with `answer` (or `max_tokens` when it was cut off, or `error`
   when it is empty or does not match `output_type`). It is kept even when its cost is unknown,
   because it is already paid for.
3. The last model call failed in a way that will not pass (a rejected key, a request the server
   refuses): stop with `error`.
4. A call was cut off and only a person can say what it did: pause with `outcome_unknown`. A tool
   with a check (`tool(verify=...)`) is asked first, and its verdict may be the call's result (see
   [A check for a side effect](#a-check-for-a-side-effect)).
   - Just before it comes `finish_stored` (3b in the code): a call whose whole output is stored
     (`tool_output_stored`) but whose result a crash took. The tool returned, so the result is
     written from the log and the tool does not run again.
   - This comes before the stops of steps 5 to 7c (a budget whose spend is unknown, a cancel, a
     spent budget, a stop from a hook or a tool, too many tool calls), which would end the run and bury a call nobody has checked.
   - When one of those stops is waiting, every cut-off call pauses, an idempotent one too, since
     its re-run would ignore the stop.
   - A call that runs another agent, whose run waits, is not cut off: that run's log says how it
     stands. It is only looked at here when a stop is waiting (see
     [Agents that call agents](#agents-that-call-agents)).
   - An idempotent call pauses too once its receiver may have forgotten its key (`key_valid_s`, see
     [Side effects and crashes](#side-effects-and-crashes)).
   - A waiting cancel is written first, as `cancel_requested`, unless the log holds it already. Once
     every cut-off call has a result, the run ends `cancelled`, whoever continues it, without being
     cancelled again.
5. A budget is set but a call's cost is unknown: stop with `error`.
6. The cancel event is set, or the log holds `cancel_requested`: stop with `cancelled`. For the run of
   an agent that goes on by itself, and of those below it, the same when a run above was cancelled, by
   that run's log (see [Agents that call agents](#agents-that-call-agents) and [A cancel](#a-cancel)).
7. The budget is spent, or the run is that of an agent that may not act (a share of $0, see
   [Agents that call agents](#agents-that-call-agents)): stop with `budget`.
   - Then `stop_run` (7b): a hook or a tool stopped the run (`StopRun`): stop with its reason.
   - Then `max_tool_calls` (7c): the model has asked for more tool calls than the run allows: stop
     with `max_tool_calls`. No call of the reply that passed the limit runs, so a run never does
     part of what one reply asked for.
8. The model asks again for a call (same tool, same arguments) whose last `loop_limit` results were
   all the same text: stop with `loop_detected` before it runs.
   - Replies are counted, not calls, so identical calls in one reply (four dice rolled at once)
     are one request.
   - A call whose result keeps changing (run the tests, edit, run them again) is progress, not a
     loop.
   - A loop whose output changes on every call (a timestamp in it) is left to `max_turns`.
   - Asking again for a result that a summary took out of the prompt is no repeat: the model could not see
     it any more ([Compaction](#compaction)). A side effect that ran is counted whatever was summarized
     since. One that was held back (step 10) is not: it did nothing.
9. A call needs approval: ask the `approve` callback, or pause with `needs_approval`.
   - With `Agent(guard=TaintGate(...))`, a side effect that outside text may have steered needs it
     too: an argument was copied from such text, or, after such text, it names an address, a URL or an
     account that no trusted text spells out, or has nothing to check. The gate reads the turns before the call's own, its
     settings and the descriptions of an untrusted MCP server's tools. The fingerprint holds the
     last two still, so a resume decides the same. Without a guard nothing changes, the fingerprint included (ADR 0010, J).
   - Besides tools marked `requires_approval`, a reply that repeats one call (same tool, same
     arguments) to a side effect that is not idempotent needs a decision for each copy after the
     first. One reply asking twice is more likely a glitch than a plan. It asks rather than
     refuses, so a batch meant twice can still go ahead.
   - Copies of an idempotent side effect all run without asking, and every copy carries the first
     copy's idempotency key, so the receiver drops the repeats and the effect happens once. The
     copies run one after another, each once the one before has a result (HN1, T-2; default taken
     2026-12-26, owner to confirm).
   - For both rules above, two calls are copies when they are written the same (key order aside),
     or when their arguments are equal once the tool has parsed and validated them: `10`, `10.0`
     and a parameter's default spelled out are the same call (N7, `_copies.py`). The first half
     matters for arguments that never parse to equal values, such as a field with a default
     factory or an `Iterable`; arguments the tool refuses have only that half. A
     default spelled out still makes another call in two places: inside a pydantic model, since
     the model tells its tool which fields were sent (default taken 2026-12-26, owner to
     confirm), and for a tool known only by its JSON schema (an MCP tool), which validates
     nothing.
   - A call to an agent (`Agent.as_tool`) needs a decision once an earlier turn's call to the same
     tool failed after it had changed the outside world (`tool_finished.partly_done`).
   - The last call of a reply that the output-token limit cut off is never asked about (step 10),
     unless the log already holds a request or a decision for it.
   - Nor is a call whose arguments do not fit the tool (`Toolbox.refusal`, an MCP tool's
     `inputSchema` included): no answer could make it run, so the model gets the `Error
     (bad_arguments)` at once and can fix the call (T-21). A person then approves only calls that
     can run. A check that says something else the second time never skips the person: the call is
     refused, not run.
   - Nor is a side effect that is held back because a summary hid that it was done (step 10).
   - Then `share` (9b): this run's agent runs beside others, on an equal share of what their caller
     had left, and its next call (a tool with `max_cost_usd`, a summary, a reply) could take it past
     that: stop with `budget`. Its caller goes on with it later
     ([Agents that call agents](#agents-that-call-agents)).
10. Calls wait for results: run them. In a reply cut off by the output-token limit (finish_reason
    "length") or by the model's context window ("context_window"), the last call may be incomplete
    even when its arguments read as whole JSON. A call cut before any input reads "{}". So that call never runs: it gets an `Error (bad_arguments)`
    result saying so, and the model can make it again. The calls before it were written in full
    and run. A log written before this rule may have acted on that call already. Then the log
    decides, as for any call:
    - a call that started is a cut-off call (step 4): an idempotent one runs again under its
      key, and any other side effect waits for a person;
    - a call sent for approval waits for its decision and runs, or is denied, as decided, with
      the arguments the person saw;
    - a call already decided runs, or is denied, as decided.

    A side effect that was done, or done in part, in a turn that a summary replaced does not run the first
    time the model asks for it again: it gets the earlier result ([Compaction](#compaction)).

    Side effects run one at a time, in the order asked, and none starts after one whose outcome is
    unknown: a refund never overlaps the charge it undoes, and never follows one nobody can vouch
    for (HN5). Read-only calls next to each other run together, and stay on their side of a side
    effect; at most `max_parallel_tools` (16) of them run at the same time, and the others wait for a
    free place. A paid read that does not fit in the budget beside the others (`max_cost_usd`) runs
    after them, and still before a side effect that was asked later. A cancel (`arun(cancel=)`) that
    comes while one of them runs keeps the next from starting: the running call ends and keeps its
    result, and the run ends `cancelled`. One that comes while the `before_tool` hooks are asked, or
    during the wait before a cut-off call is tried again, keeps that first call from starting too.
    This step may then record nothing, and the next decision reads the cancel (6, or 4 for the
    cut-off call).
    Nor does the next batch start while an agent that one of them runs is waiting. And no call that
    waits for its turn, in the same batch or a later one, starts once one of the stops of steps 5 to
    7c holds, so what the calls before it spent counts (HL-7). It gets no result: the next decision
    ends the run, and after a raise the call runs.
    `Agent(sequential_side_effects=False)` runs every call of a reply at once (ADR 0009;
    default taken 2026-12-26, owner to confirm). Proof: "the side effects of one reply run one at a
    time, in the order asked, and none starts after one whose outcome is unknown".
11. `max_turns` model calls were made: stop with `max_turns`.
12. 5 requests for this turn got no reply (`MODEL_ATTEMPTS`): stop with `error`.
13. The next request is near the limit, or over it, and a summary of old turns would help: ask for
    one (`Agent(compaction=)`; see [Compaction](#compaction)).
14. The next request does not fit `max_context_tokens`, the provider refused it as too long, or the
    last reply filled the model's own context window: stop with `context_full` (see
    [The context limit](#the-context-limit)).
15. Otherwise, call the model.

Limits in 5, 7, 7c, 8, 11, 13 and 14 are the stricter of those in `run_started` and the Agent's own, but
for a limit the caller raised ([Raising a limit](#raising-a-limit)), which is what the log says.

The order is written once, as `_DECISION_ORDER` in `agent.py` (20 steps: the last is "call the
model"), and `_decide` names the step that decided. `tests/sdk/test_decision_order.py` reaches
every step with a log made for it, so a step added without a test fails CI. It also holds a
table of every pair of steps (171; "call the model" decides only when nothing else holds): for
the 128 pairs that can hold at once, a log where both do, which the earlier step must decide;
for the other 43, the reason they cannot meet (for example, a final reply has no calls, and the
log refuses a model request while a call has no result). A pair missing from the table fails
CI. Among them: a final answer or a refusal before every stop (1 and 2 before 5 to 7), a model
failure that will not pass before every stop (3 before 5 to 7), a cut-off call before every
stop (4 before 5 to 7), an unknown cost before a cancel (5 before 6), a cancel before a spent
budget (6 before 7), every stop before a loop and the calls of the last reply (5 to 7 before 8
to 10), a loop before an approval (8 before 9), the calls of the last allowed reply before
`max_turns` (9 and 10 before 11), and `max_turns` before the breaker (11 before 12). Proof: "the decision order is pinned: every step
is reached, and where two steps could both decide, the earlier one does".

A model call that fails in a way that may pass (`retryable`: an outage, a rate limit) is not a stop.
`arun` returns at once with `stop_reason="provider_unavailable"`, and the run stays open, unless
that was the turn's fifth request (step 12). The next `arun(run_id=...)` goes through the list
again and calls the model again; step 12 counts that request too. Proof: "a provider outage
leaves the run open; 5 requests for one turn with no reply end it".

### A cancel

`arun(cancel=event)` stops a run before its next step. The step that is at work goes on to its end,
which can take long, and the process can die meanwhile. The next one has no event, only the log. So
a cancel counts from the moment the log holds it, as `cancel_requested`:

- While a model call (or the count of its tokens), a summary, the tools of a reply, an agent or an
  `approve` callback is at work, a task beside it looks at the event 20 times a second and writes the
  record once it is set, after any other record that is being written. A cancel that comes between two
  steps is read before the next one, which is then the end of the run.
- Nobody waits for the event itself. A thread that set it would then have to wake the event loop of the
  run, which `set()` may not do: asyncio's debug mode raises, in every
  `unittest.IsolatedAsyncioTestCase` too, and that wait never ends. And an `asyncio.Event` belongs to
  the first loop that waits for it. So any thread may set it, and the caller may wait for it in a loop
  of its own. (That loop is woken only by its own thread: `loop.call_soon_threadsafe(event.set)`.) The
  price is one look every 0.05 s for each step at work, of a run that was given an event: 0.1% of a
  processor core for one run, and 6% for 1,000 at the same time.
- An event that a look has seen set counts for good, for the run and its agents, also when the app
  clears it to use it again. One that is cleared within 0.05 s may be seen by nobody. So leave it set
  until `arun` returns.
- A sync tool can drive an agent in an event loop of its own (`asyncio.run`) and pass the event on. The
  agent then asks the loop of the run that called it to write the record, and waits for that for 5
  seconds at most: that loop can be blocked by another tool, or closed. Once `arun` has left the run,
  such an agent writes nothing to its log.
- The event reaches the agents of the run too. Before one of them ends for it, the log of the run
  that called it says `cancel_requested`, and so on up to the first run. Without that a crash
  between the two ends would leave a caller whose agent "gave no answer", and its model would ask
  for the same work again.
- From then on it holds whoever goes on with the run, a scan or an `arun` without the event: nothing new
  starts, no model is asked, and the run ends `cancelled`. `approve` is asked about no other call of the
  reply. Only a call whose `tool_started` is being written at that moment still runs. A side effect that
  was cut off still needs a result first (step 4), so the run can pause with `outcome_unknown` before it
  ends. A final reply that was on its way is kept (step 1), and then the run ends with `answer`. A scan
  does not wait for an approval or for the end of an outage then, in the run or in an agent it runs.
- The record is written once, and takes no result with it. When that write fails, the `arun` does
  not end, as it does for any other write: a WARNING says so, the write is tried again while the
  step works, and the next record is written only after the log was read back, since the failed one
  may have landed. A log that cannot be read just then is asked for 5 times, over 7.5 seconds: the
  next record can be the result of a payment. After that the `arun` raises. Otherwise the run ends
  `cancelled` in this process all the same.
- `arun` lets go of the run once that record is written, or known to have failed. When the step ends
  meanwhile, the run waits for the write, and for an `on_event` observer that is shown the record, as
  with any other one. `task.cancel()` cuts off the observer and not the write: it would land in what the
  next `arun` writes.
- A program that stops sets the event and cancels its tasks, often at once. The record can wait behind a
  write of the step then, or the run was between two steps. So the last thing `arun` does before it lets
  go of the lease is to write the cancel, if the log does not hold it. A write that fails is tried
  again. All of this takes 5 seconds at most, counted from the first `task.cancel()`, however many
  follow; then a WARNING says that the log does not hold the cancel. (An agent and the run that
  called it each have their own 5 seconds.)
- What a tool did is not lost to `task.cancel()` while it waits for its turn behind that record, or while
  the log is read back: `arun` waits for it in the same 5 seconds.

Known limits:

- The first `task.cancel()` waits for a write that the step itself has begun, however slow the disk. On
  a disk that never answers it takes a second one.
- A second `task.cancel()` lets go of such a write, and the record can land once the lease is free. The
  next `arun` can then fail once with "another writer" (`LogError`); the one after it goes on. Nothing is
  done twice. Nobody knows what the log holds then, so the cancel is not written either, and the WARNING
  says so. (Of 3,116 made-up runs with slow writes that got two of them right after the event, 139 lost
  the cancel.) So cancel a task once, and wait for it. The same can happen to a
  cancel whose own write takes longer than the 5 seconds.
- An observer that raises when it is shown the cancel is not reported when the step raises too: the caller
  sees what the step raised.
- A worker whose lease ran out can take the `cancel_requested` of the one that took the run over for its
  own, when its own write of that record failed. Both say the same, and the journal refuses the next
  record that it writes.

When the process dies before the record is stored (within about 0.05 s of the cancel, the time of the
write, and that of one under way), nothing says that somebody wanted to stop the
run, and the next scan goes on with it. A caller for whom that matters stores the wish itself before
it sets the event. After a restart, and before the first scan, it calls `arun(run_id=...,
cancel=event)` with the event already set for each such run: one that has ended is answered from its
log, and any other ends.

A replay does not compare where the log says `cancel_requested`, since that depends on the clock. It
gives the cancel to today's loop while the same step is at work, before the last answer that the step
waits for: a call whose own result, and the record of the agents that wait after it, are all that the log
still holds of that step. So every call that the log shows has started by then, and these are
differences: the loop does not write the cancel down before it goes on, it starts another call, also one
that only reads, or the same one again, it pauses for an approval, it leaves the run open (for the end of
an outage, say), or it goes on after a restart, where it is given only its log. Three things a replay
cannot tell. A call that took too long, or that a crash cut off, may have been cancelled as it ran, as it
waited to run again, or as its tool's check looked. The log is the same, and the replay takes the last of
them: a loop that is wrong only in an earlier one passes. When the step at work waited for nothing that
the log shows (a `before_tool` hook of a run that was just taken up again), or for agents that only read
and that may have ended because of the cancel, the cancel comes before the next step, and whether today's
loop would have written it is only seen when a person is asked next. And calls that act side by side
(`sequential_side_effects=False`) may have started together, so another one that starts is no difference.
Seldom one of them had not begun when the cancel came, or the process died after one of two agents had
ended for the cancel, and then a healthy run counts as changed: about 1 of 30,000 random logs.
Proof: "a cancel is in a run's log while the step that it found at work still runs, and before an agent
of the run ends for it: when the process dies then, the next one ends the run as cancelled and starts
nothing new", and "a cancel that cannot be written to the log takes no result with it: what the step at
work gave is stored, the cancel is written once at most, and the run ends as cancelled", and "once a run
was told to stop, no other call of that reply starts and nobody is asked about one: also when another
thread sets the event, in asyncio's debug mode too, and when it is cleared again while the step works",
and "arun lets go of a run only once its cancel is written: the end of a step cuts off neither that write
nor an observer that is shown it, and task.cancel(), once or again, only the observer and a write that
takes longer than 5 seconds, so the next arun finds a whole log", and "a program that sets the event and
cancels its tasks right after leaves a run whose log says that it was told to stop, or a WARNING within 5
seconds that it does not, and what a tool had done by then is in the log too", and "an agent that a sync
tool drives in an event loop of its own has its caller write the cancel in the caller's loop, waits no
longer than 5 seconds for it, and writes nothing to the log of a run that arun has left", and "a replay
says so when today's loop no longer writes down that a run was told to stop, forgets it after a restart,
pauses all the same, or starts another call of that reply", and "a replay tells a run to stop at the last
thing that its step waits for, also before a call starts again and while a tool's check looks, and says
so when today's loop then starts a call or leaves the run open", and "a replay finds a cancelled run of
today's loop unchanged, wherever its log says that it was told to stop: as agents wait, as a call runs
again, and when the process died then too".

### Replay and resume

Two words are easy to mix up, so here they are exactly:

- **Replay** rebuilds the state from the log and calls nothing. Opening a finished run is a pure
  replay: its result comes back with zero model or tool calls. Proof: "a finished run is answered
  from its log, with no model or tool call".
- **Resume** is a replay followed by continuing an unfinished run. Anything in the log is read back,
  never repeated. Work that was in flight when the process died left no record, so it happens again:
  - a model call is sent again. It costs tokens again and can return a different reply. That is
    safe, because nothing acted on the reply that was lost.
  - a read-only tool runs again.
  - a side-effecting tool with `tool_started` but no `tool_finished` is never run again blindly
    (see [Side effects and crashes](#side-effects-and-crashes)).

  Proof: "a crash at any write resumes without repeating work the log records".

The rules for a resume:

- The configuration must be the one that started the run: the fingerprint in `run_started` must
  match (see [Settings and the fingerprint](#settings-and-the-fingerprint)), or the resume raises
  `ReplayError`. So must the input, when one is passed. Proof: "a run continues only with the
  configuration and input that started it". One thing may differ: the tools of an MCP server, which
  somebody else can change (see [MCP](#mcp)).
- The limits are the stricter of those `run_started` recorded and the resuming Agent's own: a
  resume can tighten a limit, never loosen one, unless the caller says so
  ([Raising a limit](#raising-a-limit)). Proof: "a resume runs under the stricter of the
  logged limits and its own".
- A run left open by `provider_unavailable` is resumed like any other: `arun(run_id=...)` with no
  input calls the model again. It waits for no person, so call it later, with backoff.
- Everything else (prices, `temperature`, `max_output_tokens`, `reasoning_effort`, `metadata`,
  `approve`, hooks and callbacks) comes from the Agent that continues the run.
- The fingerprint and the prefix hash include the output and tool schemas as pydantic writes them.
  A pydantic upgrade between a pause and its resume can change those bytes, and the resume then
  raises `ReplayError`.

### Raising a limit

A run that `budget_usd`, `max_turns`, `max_context_tokens` or `max_tool_calls` ended has often done
work that cost money, and an Agent with a higher limit does not bring it back: a resume that says
nothing never loosens a limit. The caller can say it:

```
await agent.arun(run_id="r", raise_limits=RunLimits(budget_usd=2.0))
```

- The raise is written to the log (`limits_raised`), and the run is open again. It goes on from its
  log: a reply is not paid for twice, a call that ran does not run again, and a call that was
  waiting starts under the idempotency key it always had.
- The new value is the run's limit from then on, whoever continues it, also when the Agent's own
  setting is lower. That setting is what ended the run, and after a crash nobody is there to
  repeat the raise. To tighten such a run again, start a new one.
- A limit left at None stays as it is, so a number that is missing never takes a budget away.
- A run that ended `context_full` can also get a `max_context_tokens` it never had (its server refused
  the request), and the same number again from an agent that now has `compaction=`: room is what it
  lacked. It then compacts and goes on, and the turn has all its tries for a summary again (CTX-R2).
  When no summary can be asked for, the refused request is sent once more, for a server that was started
  with a larger window. Proof: "a run that ended context_full goes on with a larger limit, or with
  compaction when a summary can make room, also when it never had a limit and its server refused the
  request, and it repeats nothing" (CTX-N5; ADR 0011, 14). No summary can when the task fills the window by
  itself, or when a server refused a conversation with signed reasoning whose last results are short: the
  raise is then a `ValueError`, and only a larger window helps.
- Otherwise `ValueError`, and nothing written, for a lower value, for a limit the run does not have, for a run
  that ended another way (`answer`, `cancelled`, a `StopRun`), and when the run would stop again at
  once: the agent decides once on the log as it would be, so a budget still under what was spent is
  refused. The same raise sent twice does not pay twice for a summary that came and was no use, and
  writes nothing unless there is something new to try. A summary call that got no reply is tried again
  by each raise; one that was sent counts at its worst case, so `budget_usd` bounds them.
- A raise of a budget reaches the agents that the run had called, and goes on with their work. The
  run of such an agent, once it has ended, refuses a raise of its own: its caller has read how it
  ended, and may have acted on that ([Agents that call agents](#agents-that-call-agents)).
- `loop_limit` cannot be raised: the same call with the same result, once more, is not progress.

Proof: "a run that a limit ended goes on only when the caller raises that limit, and repeats
nothing". (Default taken 2026-12-27, owner to confirm.)

### Budget reservations and crashes

A model call lost in a crash was paid for, and its reply never recorded. So before a request is
sent, the agent appends `model_requested` with the call's worst case, its reservation: the prompt
tokens it can hold, at the dearer of the input and cache-write prices, and `max_output_tokens` at
the output price. With a price that has steps (`Price(tiers=...)`), it is the most that any prompt
up to that size can cost, so a call that may pass a step is reserved at the rates above it. When the
request only adds to the last one, and the model that answered that one is the model this one is
sent to, its prompt is at most the tokens the provider counted then, plus one for each new UTF-8
byte (a token is at least one byte) and 2,048 of slack (L-C16). Otherwise it is the whole request's
size in bytes, plus the output schema and the slack.

With server-side fallbacks on (`AnthropicProvider(fallbacks=...)`), one call can bill several
models: one that declines part way through its reply is billed for its prompt and for what it wrote,
and the next one for the prompt, that text and its own reply. So the reservation adds up the worst
case of every model that may serve the call, each at its own price, and a lost attempt is charged
the same (C-7). ADR 0009 first said "the dearest of them"; that is no bound when two are billed.
With `fallbacks="default"` the API picks the model, so the dearest other model in `prices=` stands
for it. The agent's own model under a dated name is no other model, so its price does not stand for
a fallback's. A fallback with no price makes the reservation unknown, and the Agent warns about it
when a budget is set. `provider.fallbacks` is read once, when the Agent is made. Any list of strings
is read as model names. A value that is neither a list of strings nor `"default"` (a provider of
your own may use the name for something else) is not used, and an Agent with prices warns that each
call is reserved at the main model's price alone (default taken 2026-12-26, owner to confirm). The
run counts that reservation as spent until the call's next record replaces it: a reply, with the
reply's own cost, or `model_failed`, with the cost of its lost attempts alone. A request that never
gets either stays counted at its reservation. Attempts a provider reports as lost (`lost_attempts`:
a timeout or a dropped connection after sending) are charged one reservation each.

The agent calls the model only while the spend is under the budget (step 7). So spend stays within
the budget plus the last call's worst case. That is one reservation for each attempt of that call
that may have been billed: its reply's own attempt, and each attempt it lost. A call that lost no
attempt adds one reservation at most, so then spend stays within the budget plus one reservation.
Proof: "spend stays within the budget plus the last call's worst case, crashes included".

The bound has limits, and they are stated here:

- It is about model calls. What a tool spends is known only once the tool says so. Nothing starts
  once the spend has reached the budget, so tool calls pass it by what those that were running then
  cost: at most `max_parallel_tools` (16) of them, or every call of a reply with `None`. Proof: "once
  the budget is spent, no call of the reply that is still waiting for its turn starts: only those
  already running go on". On top comes what a thread spends after its call timed out.
- A tool can say the most one call costs (`tool(max_cost_usd=...)`). Then what running calls can
  cost is counted before the next one starts (`tool_reserved`, or `tool_started` for a side effect),
  and they pass the budget by one call at most. An attempt whose end nobody saw (a crash, a timeout)
  stays counted at its most, or at what it reported when that is more. This is careful: the attempt
  may have cost less. One that ended because its agent waits for somebody stays counted for its most
  while the call waits, and when the call starts again, for what it had reported (`ctx.report_cost`).
  An amount that a tool gives with its result only (`ToolResult(cost_usd=...)`) is lost at a wait:
  report what was spent before the tool asks. Proof: "a call whose tool says the most it can cost counts for that until it
  has ended, so a crash in it, or calls beside it, pass the budget by at most one such call". A tool
  that spends more than it said is logged as a WARNING, and the bound is off by the difference.
- A paid tool that says no such amount leaves nothing behind for what it had not yet reported when
  its process died: the run cannot know that it was going to cost anything. If the call runs again,
  and turns out to be a paid one, the Agent logs a WARNING that says so.
- Agents that run side by side pass the budget by one model call together, as one alone does
  ([Agents that call agents](#agents-that-call-agents)). What their own tools cost comes on top, by
  the rules above for each of them.
- It holds as long as the record that reports a provider's lost attempts (the reply, or
  `model_failed`) reaches the log. If a crash loses that record as well, those attempts are not
  charged; the request itself still is, once, and the breaker (5 requests per turn) bounds how
  often that can happen.
- It assumes that a reply costs no more than its reservation. A server that counts more input
  tokens than the request has bytes, plus the slack, or a provider that reports a cost above the
  reservation, can pass it. So can a router that serves the call with a dearer model and does not
  say so beforehand (only `provider.fallbacks` tells the agent), and `fallbacks="default"` when the
  API picks a model dearer than every one in `prices=`, or more than one of them.

Without a price (for the model and each fallback) or `max_output_tokens`, a call cannot be bounded:
a call that gets no reply then makes the cost unknown, and with a budget the run stops with `error`. The Agent warns about that
when it is made (once per model in a process). It refuses (`ConfigError`) a budget that no call
could ever be measured against: no price, and a provider that reports no costs. A step that fails
the same way on every resume cannot buy the call forever: after 5 requests for one turn with no
reply, the run ends with `error`.

## One driver per run

Two callers driving one run at once could both send the same email: a double-clicked Approve sends
two `arun` calls with the same approval at the same moment. So `arun` holds the run's **lease** for
as long as it drives the run, and a second caller gets `RunBusyError` at once, without waiting. A
journal provides the lease (`LeasingJournal.lease`). For a journal without one, the agent still
stops a second driver in the same process. The guard is keyed by run id alone, so two journal
objects over one store (one per request, say) are still one run. Across processes that journal is
on its own, and the agent logs a warning saying so when it is built, once per journal class. A
child made by `os.fork()` starts with no run marked busy. Proof: "two callers that reach the same
step perform it once".

`arun(run_id=...)` with no input reads the log before it takes the lease. A run that does not exist
raises `ValueError` and leaves nothing behind, not even a lock file. A finished run is answered from
its log without the lease, so it can be read even from a folder this process cannot write to.

`aget(run_id)` reads a run without the lease: no writes, no model or tool calls. It is safe in a
status page, even while another caller drives the run. A pause is reported only once the log records
it. A side effect that started and has no result may be running right now, or a crash may have cut
it off: the log cannot tell those apart, so `aget` reports `stop_reason=None` ("not finished") and
lists the call in `unknown_outcomes`. The next `arun` decides, and when only a person can answer it
writes `outcome_requested`; from then on every reader sees `outcome_unknown`.

## Recovery after a crash

A log makes a run able to go on, and somebody still has to call `arun` again. `meshloop.recovery` is
that somebody, once per call:

- `scan(journal, agents)` continues every run that was left in the middle, each once, by the agent
  whose fingerprint its log stores, `at_once` at a time. Each run is driven under its lease, so scans
  at the same moment, or beside a live worker, never drive one run twice: a run whose lease is taken
  is left alone. A run that waits for a person is left alone too, whatever its last record is. A run
  that fails to go on is logged and stays for the next scan, and stops no other.
- A run left open by an outage is continued, but not by every scan. It ends with `error` after 5
  requests for one turn without a reply (`MODEL_ATTEMPTS`), so scans that asked every minute would
  end every open run within minutes of an outage. A scan leaves such a run alone until `outage_wait`
  (60 s) after its last failure, and six times longer after each further one: 1, 6, 36 and 216
  minutes. So an outage has to last more than four hours to end a run that only scans continue. The
  failures and their times are in the log, so the waits hold across restarts and between workers.
  The price is that a run may wait on after the provider is back; `outage_wait=0` continues it now
  (default taken 2026-12-26, owner to confirm). A run whose last model call may have been billed
  goes on the same way, with a new request, and its reservation stays charged.
- A model call that ended with its process got no reply either, so it uses up one of the 5 requests.
  A worker that dies again and again soon after each start (a bad deploy, a machine without memory)
  would use them all up within seconds, and end every open run for good, for no fault of theirs. So
  a scan holds such a run back as well. The first call that was cut off is repeated at once, because
  most crashes happen once and one crash should delay nothing. After that a scan waits `outage_wait`
  from the last request, then six times longer each time: 0, 1, 6 and 36 minutes. A run whose
  cut-off tool call started another run waits as long as that one has to, since the tool asks that
  run's model again at once. Deaths under a scan do not bring a run to the end after the fifth
  request: three pickups with nothing done set it aside (below), and so do four unanswered requests,
  whatever `pickup_limit` is, when the process died under the last pickup and that one counts. The
  one request that is left is for the person who puts the run back. A scan sends it by itself only
  to a run whose four went unanswered with no counted pickup since: in an outage, under a plain
  `arun`, or beside a run that killed the process. If the last one is cut off as well, the run stays
  open and set aside, the WARNING says that no request is left, and the run ends with `error` once
  somebody goes on with it. The requests of an agent below the run count too, those of an
  `Agent.as_tool` agent also when it has a journal of its own, which the scan then reads.
  `set_aside` cannot, since it gets no agents: with a high `pickup_limit` only the WARNING of the
  scan names such a run, and `set_aside` can still list one whose agent has got further since, which
  a scan goes on with. A tool of your own that runs an agent on another journal is out of sight for
  both, and that agent can end with `error`. That end still guards against paying for ever: in an
  outage, with `pickup_limit=None`, and for a program that calls `arun` itself. It also comes when
  five scans that were cancelled, not killed, each cut off the same call. `arun` never waits (the
  wait after a cut-off call: default taken 2026-12-29, owner to confirm). Proof: "a worker that dies
  again and again soon after each start ends no open run: a scan waits longer each time before it
  repeats a model call that ended with its process, and sets the run aside before the last one".
- When a tool of one agent runs another on the same journal, a crash leaves both runs open, and the
  parent's tool is what continues the child and takes its answer. A scan that drove the child as
  well would hold its lease when the tool asks for it, and the parent would get `RunBusyError` as
  the tool's result and could finish with a wrong answer, for good. So a scan first reads every open
  log, and leaves out a run whose id is the idempotency key of a call that is cut off in another
  open run (`run_id=ctx.idempotency_key`). Cut off means here: the last reply asked for the call and
  the log has no result. `tool_started` would not do, since a plain `@tool` writes none. A second
  copy of an idempotent call counts under the first copy's key, which it will start with, so it gets
  the child that the first copy gave up on. A child run with any other id looks like a run of its
  own, since the scan does not read `run_started.parent_run_id` yet: do not pass its agent (the run
  is then left alone, with a WARNING), or leave it out with `where=`. A run left to its parent stays open until
  that call has a result or a person is asked what the call did, also when no scan can continue the
  parent; an INFO line names both. A call that a person was asked about never runs again, so from
  then on a scan continues its child as a run of its own, unless a copy of that call still has to
  run: the copy goes on with that child. A run that waits for a person is not continued (but for one
  that only asks what agents of it did, see below), but each scan reads its log too, so that the
  children of its other calls are left to it.
- The lease of a killed worker can outlive it: always in Postgres, and in SQLite when the dead
  process cannot be seen (Windows, another container). Its two leases were renewed at different
  moments, so the one on the parent can run out first, and the parent's tool would then find the
  child busy. So before a scan continues a run whose cut-off calls will run again, it takes the
  run's lease, and under it, for a moment, the lease on the key of each such call, and so on down.
  If one is taken, the run waits for the next scan, with an INFO line; if a child's log cannot be
  read, with a WARNING. A run whose next step is to ask a person what a call did, or to end, calls
  no tool, so it does not wait: the question is written even when the child's log is damaged. The
  look leaves a lease row, or an empty lock file, for a call that started no run. It cannot see a
  child run with an id of its own, and an `arun` by hand does not look: after a kill, wait
  `lease_ttl` (30 s) before you resume such a parent, and answer a paused one (`outcomes=`) when no
  scan is driving a child of it.
- A run can kill whatever process drives it: a tool that crashes the interpreter, or one that needs
  more memory than there is. No code of meshloop runs after that, and before this rule every scan
  died in the same run and the runs after it were never finished. So a scan writes `run_picked_up`
  to a run's log before it goes on with it, with the number of pickups in a row. Only something done
  starts the count again: a reply of the model, a failed call that the process outlived, a result, a
  question to a person or what they decided (`state.is_progress`). Something done in a child run
  that the run waits for counts too, when it is on the same journal. When the child has a journal of
  its own, that is read as well, if it runs behind an `Agent.as_tool`. A tool of your own that runs
  an agent on another journal is out of the scan's sight: three deploys while that agent works set
  the caller aside, however far it got. `try_again` puts that parent back, and the child goes on
  from its own log. A record that only says that work starts or what it costs does not
  (`model_requested`, `tool_started`, `tool_reserved`, `tool_spent`, `run_resumed`,
  `children_waiting`): a run that kills its process writes those each time. Four things follow:
  - Runs whose last pickup came to nothing go on one after another, the fewest pickups first. The
    next one starts once the one before has got something done, by the logs, or has ended. So at
    most one of them can be to blame for the next crash. Those that got something done go on beside
    it: a run that takes hours does not hold up the rest (one deploy right after a scan began can
    leave every run it had picked up under suspicion). The price is that the next crash can stop
    such a run too, and a person is asked about a side effect of it that was cut off (default taken
    2026-12-29, owner to confirm).
  - The healthy runs go first, all together, and the others start once each healthy one has got
    something done, or 10 seconds later. A healthy run can be in the middle of a model call or a
    tool that takes an hour, and it held up all the others as long as that. A run that may be to
    blame does hold up those behind it while it is in one long step, for as long as its timeout
    allows, and with `at_once` long runs at work no other run has a place. Several workers that scan
    at the same moment keep to this as well: when a log shows a pickup that was not there when the
    scan first read it, the run goes on with these last ones.
  - **A run is set aside only after a crash that no other run of that scan can have caused.** When
    the process dies while two runs are at work, nobody can say which one did it, whatever each had
    got done before. So the pickup that would set a run aside counts only when the scan drives
    nothing else at that moment, and nothing else starts until the run has got something done (or, when
    a run with few requests left waits behind it, see below, for at least 60 seconds). The
    run waits to be alone: until all others of the scan have ended, those that got something done
    too. After 10 minutes it goes on beside them, and `run_picked_up` is written with the count as
    it was. All such runs of a scan share these 10 minutes: they start once the first wait is over, and
    a run whose turn comes later than that goes on at once. (The pickups before that one do count
    beside others: they only put the run last.) With
    `pickup_limit=1` the first pickup is that one, so then every run waits to be alone. The price is
    that a run which does kill its process, beside others that take longer than 10 minutes, does so
    again at each scan, 10 minutes or more apart, until it is alone once; they get further in
    between. The other choice was to leave it until it is alone. That can be never on a busy worker,
    and most runs on their last pickup are healthy ones that two deploys had stopped (default taken
    2026-12-29, owner to confirm). A scan knows only the runs it drives itself. A program that also
    calls `arun`, or a second scan, in the same process can take a run of this one down with it, and
    that counts.
  - **A run whose model has few of its 5 requests left goes first, and alone.** A pickup that does
    not count still sends a request, and after five without a reply the run would end with `error`,
    for good. Setting it aside before that would hold it to account for crashes that another run may
    have caused. So a scan begins with these runs, one at a time, before it starts any other: those
    with one request left, and those with two whose last pickup came to nothing. What such a run
    does next is ask its model, so the healthy ones wait for one model call each time, and for 60
    seconds at most, all these runs together. A healthy run gets its reply. One that kills the
    process does so alone, and is set aside with one request left. A model that never answers holds
    up nobody after the 60 seconds: the healthy runs go on beside it, and a WARNING names the run. With
    `at_once=1` there is no place beside it, so there they wait until that call returns or times out.
    Once one of these runs has its reply and works on, or the 60 seconds are over, those behind it
    wait until the end of the scan, for the same 10 minutes at most as the runs on their last
    pickup, and no longer for each other either. A run with two requests left then goes on beside
    others, and that pickup does not count. One with a single request left does not: it is left for
    the next scan, with an INFO line. **The price**: no crash of another run in the scan ends a
    healthy run or sets it aside, but for one whose model takes longer than those 60 seconds: its
    request, which can be its last, is then open to a crash of the healthy ones. That crash counts
    as its own, so it can be set aside for it, until `try_again`. The same holds for a run on its last
    pickup that got nothing done in its 60 seconds alone. And such runs can wait long. While
    a model of one of them never answers, those with one request left wait for another worker, or
    for that request to time out. After an outage of more than about 43 minutes every run that was
    open has used up four requests, and a worker finishes those one after another, not `at_once`.
    More worker processes make it faster, since each drives another run. (After three failures, or
    fewer, they go on side by side.) A run that kills its process as soon as its model answers
    cannot be told from one that three deploys stopped: both are set aside (default taken
    2026-12-29, owner to confirm).
  - To see which runs these are, a scan reads the logs of the agents below each run before it starts
    any. A journal that an agent has for itself gets 5 seconds for each such read. One that does not
    answer counts as one that cannot be read, a WARNING says so, and this scan does not ask it again.
    The price: a run whose agent has one request left there can then go on beside others (default
    taken 2026-12-29, owner to confirm).
  - Proofs: "after a crash, the runs that may have caused it go on one after another, each as soon
    as the one before has got something done, also when several workers scan at once; and no run is
    set aside while a worker drives it", "a healthy run that takes hours over one step holds up the
    runs that may have caused a crash for 10 seconds, and for 10 minutes, counted once for all of
    them, those that the next crash would set aside", "a run is set aside only after a crash that no
    other run of that scan can have caused: beside another run, the pickup that would do it does not
    count. The exception is a run that was alone, and had got nothing done when its time for that
    was over", "a run whose model has nearly used up its 5 requests goes on alone, before the other
    runs of a scan: until its time for that is over, no crash of another run takes its last request,
    or sets it aside for those that died, also when they were sent by an agent with a journal of its
    own", and "one that never answers does not stop a scan with `at_once` of 2 or more: the runs
    whose model has few requests left hold up the healthy ones for 60 seconds, all of them together,
    and the journal that an agent has for itself for 5 seconds, each with a WARNING".
  - After `PICKUP_LIMIT` (3) pickups in a row that count, a run is **set aside**: no scan picks it
    up, and each scan names it in a WARNING. `set_aside(journal)` lists these runs with their count
    and the time of the last pickup, `try_again(journal, run_id)` puts one back, and
    `arun(run_id=...)` drives one at any time. A worker that drives a run for the third time has
    written that pickup already, so both take the run's lease for a moment first: a run that
    somebody drives is not set aside. One pickup more is allowed to a run that only has to ask a
    person, for the first time, what agents of it did that got nothing done in 3 starts in a row. `scan(..., pickup_limit=)` changes the limit, and None
    switches it off (default taken 2026-12-27, owner to confirm).

  Only a pickup that nobody came back from counts. When the run raises (a bug in a hook, a service
  that a hook needs is down) or the scan is cancelled, the process is alive, so the run did not kill
  it, and the scan takes the pickup back: it writes `run_picked_up` once more, with the count from
  before. It does the same when the run came back with nothing done, as one does whose agents still
  wait. So an outage of any length sets no run aside, and the first scan after it goes on. The
  price is two records in the log of such a run for each scan. What the log cannot tell apart is a
  crash and a deploy that kills the process (SIGKILL): three of those in the middle of one slow
  read-only tool, or of one model call, set a healthy run aside. It is only delayed: nothing in it is
  lost or ended. An idempotent side effect that kills its process has a limit of its own as well:
  after 3 starts a person is asked (an agent run as a tool: after 3 in a row with nothing done).
  A paid tool that kills its process is paid for once by the `arun` that started it and at most 3
  times more by scans. When the disk is too full to take a pickup back,
  it counts, and a WARNING says so. The count covers what a scan does. A program that calls `arun` in a
  loop of its own must count for itself, or leave every run that has a log to the scan, as
  `examples/worker.py` does. A log too large to load into memory kills the scan before the pickup is
  written, and is not covered. Proof: "a run that kills its process stops the recovery of no other
  run, and is set aside after 3 pickups in a row with nothing done", and "only something done starts
  the count of a run's pickups again, in the run or in an agent it runs: not that a call starts, and
  not what it costs".
- A run whose last record is `children_waiting` paused because an agent it runs waits (see
  [Agents that call agents](#agents-that-call-agents)). A scan reads that child's log, and continues
  the parent once the child no longer waits for a person: it ended, or its `outage_wait` is over. It
  does not continue a child that a person still has to decide on, nor its parent.
- A run that asks a person only what agents of it did (`outcome_unknown` for calls of
  `Agent.as_tool`) needs no answer once the runs of those agents have ended: their logs say it. So a
  scan continues it then, and it reads there what they did. While one of them is open, or when the run
  also asks about any other call or for an approval, it waits. Proof: "a run that asks a person only
  what agents of it did goes on with a later scan once the runs of those agents have ended, and one
  that asks about any other call too waits for the answer".
- A run whose log could not be read is not continued by that scan, even if a second read would
  work, because the scan does not know which of the other runs are its children.
- `deploy_check(journal, agents)` lists the open runs that none of the new release's agents could
  continue, since a run continues only with the configuration it started with
  ([Settings](#settings-and-the-fingerprint)). Let them finish first, or give the new release an
  agent with the old configuration as well. Pass it every agent; those behind `Agent.as_tool` are
  found through the agents that have them. It also lists a run that waits for an agent whose own run
  had ended at its budget, when the release changed that agent. It looks in the journal it is given
  only, so it does not see the run of an agent with a journal of its own.
- A run that waits for an agent that a deploy changed cannot get that agent's result, though its own
  agent is the same. The other agents that the same reply asked for go on, those whose turn does not
  come after the changed one. When nothing of the run can go on, a scan tries it once. After that
  each scan names it in a WARNING and leaves its log as it is, until a version that has the old
  configuration goes on with it. While the run of the changed agent is open, only such a version can
  end it: a cancel by another one ends neither run, and the caller then asks a person, whose answer
  is refused as long as that run is open. Once it is over, as at its budget, a cancel ends the caller.
  Proof: "a run that waits for an agent that a deploy has changed is in the list of `deploy_check`,
  also when that agent's run had ended at its budget. Scans go on with the other agents that it waits
  for, and when none can go on, they leave it alone after one try, with a WARNING, so its log does
  not grow. A cancel ends it once that agent's run is over".

Both start from the journal's `unfinished(limit, paused=...)`: the ids of the runs whose log has no
`run_finished`, in order. Every journal of meshloop has it. The databases read one record per run,
the last one in the index; `JsonlJournal` reads the last line of every file, and the whole of each
log that has not ended. A run whose last record is damaged is in the list, since nothing shows that
it ended. The exception is a damaged record in a database that still starts as a `run_finished`:
that run did end, so there is nothing to continue, and `load` reports the damage. (`JsonlJournal`
lists that run too: a line whose checksum does not match says nothing.)

A scan refuses a journal without a lease, because it could then drive a run that another worker is
driving. Proof: "after a crash, one scan continues every open run once, and two scans never drive
one twice". `examples/recovery.py` shows all of it, and `examples/worker.py` is a whole worker to
copy: it takes new work from a table, scans when it starts and every minute beside that work, names
the runs that need a person, and on SIGTERM finishes the runs it has. A task leaves the table only
once its answer is stored, so a worker that dies between a run's end and that loses no answer (the
answer can be stored twice, so store it under the run's id), and a task whose log cannot be read stops
none behind it. Its tests kill it with a real SIGKILL.

What meshloop is not: it has no queue, no timer and no UI, and none is planned (default taken
2026-12-26, owner to confirm). It is a durable log, with resume and this scan. When to call the
scan, how a new task reaches a worker, what wakes a run up at a given time, and what a person sees
belong to the application: a web framework, cron, a queue you already run, or a workflow engine.

Two things other durable engines have are not built either (default taken 2026-12-27, owner to
confirm), so here is what to do instead:

- **A message to a run that waits** (a signal). A paused run takes the decision or the report it
  waits for, and no free text. Put the text in that report, or let the run end and start the next
  one with it.
- **A fork from step N of an old run.** A log belongs to one run id, and its keys come from that id,
  so a copy under another id is refused. Start a new run whose input holds what the old one had
  found out. Its side effects are new ones, with new keys.

### The random-kill suite

The other crash tests stop a run at a write they choose. `tests/chaos` kills a real process: a child
drives an agent that charges cards, sends emails and asks for an approval, the parent kills it with
`SIGKILL`, starts another that continues the run, and up to four kills later reads the log and the
outside world's own books. A run is wrong when a side effect happened twice or under a wrong key,
when a record that `append` had acknowledged is gone, when the log does not load, when the final
answer is not what the books add up to, or when opening the finished run does any work. It kills at
each numbered point between two steps in turn, and at random moments. A test plants a bug (an email
tool that calls itself idempotent and is not) and checks that the suite finds it.

A second agent (`tests/chaos/family.py`, `--family`) covers three newer paths at once. A shop hands two
orders to a clerk, which is an agent run as a tool with a log of its own; it writes a summary for its
old turns three times; and its `max_turns` ends it twice, after which the caller raises it. So a kill
also lands between a child's last record and its parent's, in the call that writes a summary, and
between the end of a run and its raise. The checks are the same, over all three logs. Two more: the
parent counts what each child run cost once, and no result is lost to a summary (the scripted models
know nothing but what they are sent, so a lost result would be asked for again).

Large sets, run on a busy laptop (macOS, Python 3.14): the first two rows on 2026-12-26 (seed 20261226),
the others on 2026-12-27 (seed 20261227; on Postgres four processes at once, seeds 20261227 to 20261230):

| Agent | Journal | Runs killed at a crash point | Runs killed at random moments (kills) | Side effects cut off | Went wrong | 95% upper bound (random kills) |
|---|---|:-:|:-:|:-:|:-:|:-:|
| one agent | `JsonlJournal` | 104 | 1,000 (2,344) | 1,190 | 0 | 0.30% |
| one agent | `SqliteJournal` | 104 | 1,000 (1,847) | 830 | 0 | 0.30% |
| one agent | `PostgresJournal` | 106 | 1,000 (2,470) | 214 | 0 | 0.30% |
| with a child agent, summaries and raised limits | `JsonlJournal` | 170 | 1,000 (2,458) | 870 | 0 | 0.30% |
| with a child agent, summaries and raised limits | `SqliteJournal` | 170 | 1,000 (2,463) | 796 | 0 | 0.30% |
| with a child agent, summaries and raised limits | `PostgresJournal` | 170 | 300 (746) | 156 | 0 | 0.99% |

The commands: `python -m tests.chaos.harness --journal jsonl --points --runs 1000 --seed 20261227`, with
`--family` for the second agent; `MESHLOOP_CHAOS_RUNS=1000 python -m pytest tests/chaos -q` runs both, on
Postgres too when `MESHLOOP_PG_DSN` is set. On Postgres fewer kills cut a side effect off, because more
of a run's time goes into the database.

An earlier set reported two runs, and both changed the suite, not meshloop. One was a wrong alarm:
a person had rightly reported that a cut-off charge did not happen, and then its copy charged, once.
In the other the connection to Postgres broke during a write, which is a `StorageError` and an open
run ([Stop reasons](#stop-reasons-and-exceptions)); the suite now continues such a run, as a worker
would, at most three times, and prints how often it did (in the set above: never). A test pins each.

A bound is not a proof that the rate is zero, and what a kill cannot show is a power cut: the
operating system keeps what a killed process had written (see [Writes and syncs](#writes-and-syncs)).
It also shows only what these two scripts do: not a child of a child, nor a budget shared between agents
that run side by side.
Every pull request runs the crash points and 40 random runs per journal from a fixed seed, and 20 of the
second agent (its crash points on JSON lines only), about three minutes in all; the nightly `chaos` job
runs 2,000 and 1,000 from a new seed. Postgres gets a tenth of the random runs, and its crash points at
night only, since each kill there waits for a lease to run out.
Proof: "an agent killed with SIGKILL at any crash point, or at a random moment, and resumed repeats
no side effect, uses no wrong key, and gives the right answer from a valid log", and for the second agent
"an agent that runs another one, summarizes its old turns and has its limit raised, killed with SIGKILL
at any crash point or at a random moment and resumed, repeats no side effect, loses no result and counts
what each child run cost once".

### What each protection is for

The suite above says that the whole holds. It does not say which part does the work. So
`tests/chaos/ablation.py` switches off one protection at a time, in a copy of the source, and runs
the crash points again on `JsonlJournal` and `SqliteJournal`. A run went wrong when the check above
finds anything. Run on 2026-12-27 on a busy laptop (macOS, Python 3.14, 5 minutes) with
`python -m tests.chaos.ablation`; where two processes race, the counts differ a little each time:

| Switched off | Runs that went wrong | What went wrong (runs) | A person was asked |
|---|:-:|---|:-:|
| nothing | 0 of 212 | nothing | 32 |
| nothing, with two processes on one run | 0 of 212 | nothing | 32 |
| a side effect's start is logged before it runs (`tool_started`) | 174 of 174 | a side effect the log does not know about (174); a side effect happened twice (16) | 0 |
| a cut-off side effect waits for a person | 16 of 212 | a side effect happened twice (16) | 0 |
| a call that starts again keeps its idempotency key | 48 of 212 | a run could not be finished (48) | 32 |
| two copies of one idempotent call share a key | 214 of 214 | a charge went out under a wrong key, or two (214) | 32 |
| a model call is logged before it is sent (`model_requested`) | 194 of 194 | a model call the log does not know about (194) | 32 |
| the lease, with two processes on one run | 208 of 212 | a worker stopped with an error (208) | 32 |
| the journal's rule of one event per place, with two processes on one run | 0 of 212 | nothing | 32 |
| both: the lease and that rule, with two processes on one run | 208 of 212 | a worker stopped with an error (109); an acknowledged record was lost (87); a model call the log does not know about (84); a side effect the log does not know about (74); a side effect happened twice (73); a run could not be finished (35); a charge went out under a wrong key, or two (1) | 47 |
| nothing, with a check for each side effect (`verify=`) | 0 of 252 | nothing | 0 |
| the check is asked before a person is | 0 of 252 | nothing | 48 |
| nothing, with a run that kills every scan | 0 of 8 | nothing | 0 |
| a scan sets a run aside after 3 pickups | 2 of 8 | every scan was killed (2) | 0 |
| a scan drives the runs that may be to blame last | 0 of 8 | nothing | 0 |
| both: a scan drives the runs in order and sets none aside | 8 of 8 | a healthy run was never finished (6); every scan was killed (2) | 0 |
| a record is synced to the disk before it counts (`fsync`) | 0 of 212 | nothing | 32 |

How to read it:

- With everything on, no run goes wrong, and a person is asked about the emails and refunds that a
  kill cut off. With a check for each tool, nobody is asked.
- A changed key never reaches the payment service: the fold refuses a log in which a call starts
  again under another key. So those runs stop, and nothing is charged under a wrong key.
- The lease and the journal's own rule (one event for each place in the log) guard the same thing.
  Without the lease the second worker's write is refused, so it stops with an error and no harm is
  done. With the lease the rule has nothing to do. Without both, side effects happen twice.
- A scan's two rules for a run that kills are a pair as well. Without the limit the healthy runs still
  end, since they go first, but no scan ever survives. Without the order the limit alone saves them,
  after 3 deaths. Without both, no healthy run after the bad one is ever finished.
- The last row shows a limit of the suite: a killed process loses nothing that it had
  handed to the operating system, so no kill can show what `fsync` is for. It is for a power cut (see
  [Writes and syncs](#writes-and-syncs)).

A test checks on every pull request that each edit still fits the source and that each row is in this
table; the numbers are from the run above.

## Stop reasons and exceptions

Every run ends in exactly one `StopReason`, never in an exception, apart from one known limit (see
[Tools](#tools)). The stop reasons are `answer`, `max_turns`, `max_tokens`, `budget`, `max_tool_calls`,
`loop_detected`, `cancelled`, `context_full` (the conversation no longer fits, see
[The context limit](#the-context-limit)), `refused` (the model declined, or the content filter stopped the
reply), `error`, and three that leave the run open (`result.finished` is false). Those three are
the two pauses, `needs_approval` and `outcome_unknown` (`result.paused` is true for both), and
`provider_unavailable`, a provider that still failed after its own retries in a way that may pass.
That one waits for no person: call `arun(run_id=...)` again later, with backoff. A run that waits for
another agent's run takes that run's reason, and names it in `result.waiting_children`. Failures the run
can handle become a stop reason or a tool error the model can read. Proof: "30+ failure cases end
in a defined stop reason; 0 hangs, 0 crashes".

Apart from that known limit, exceptions are only for misuse, for bugs, and for storage that fails:

- `ConfigError`: settings that cannot work, raised when the Agent, a tool or the provider is made.
- `ReplayError`: continuing a run with a different configuration or input.
- `RunBusyError`: another caller drives the run.
- `LogError`: a broken log. Its subclass `StorageError` means the storage failed: a full disk, a
  permission, a file at a log's path that the journal did not make. The `OSError` or
  `sqlite3.Error` is its `__cause__`, and the run resumes once the cause is fixed. Proof: "a
  storage failure raises StorageError, and the run resumes once it is fixed".
- `ValueError`: a `run_id` that UTF-8 cannot encode, or `arun(run_id=...)` with no input for a run
  that does not exist.
- `TypeError` or `ValueError`: bad `approvals=`, `outcomes=` or `raise_limits=`.
- `TimeoutError`: a hook, `on_event` or `on_delta` did not answer within `hook_timeout_s`.
- `RuntimeError`: `run()` or `get()` called inside a running event loop (use `arun` or `aget`).

When each one is raised:

- `ConfigError`, `ReplayError`, `RunBusyError`, `RuntimeError`, and the `ValueError` and `TypeError`
  of this list are raised before anything is written. So is a `LogError` for a log that cannot be
  read.
- A `LogError` for an event the agent itself was about to write that cannot follow the log (only a
  meshloop bug can produce one) is raised before that event is written, so the log stays readable.
- A `StorageError`, and a `LogError` for a write that another writer got to first, can come from
  any append. The events written before it stay in the log, and the next `arun` carries on from
  them.

A memory outage is none of these (see [Memory](#memory)): only `MemoryContext(strict=True)` turns
it into `MemoryBackendError`, and that too is raised before anything is written.

A provider that breaks its contract (a stream that ends without the reply) raises `TypeError`
after the request was recorded, like a bug in a hook.

A tool's failure does not reach the caller of `arun`: it becomes a result or, for a side effect
whose outcome is unknown, a cut-off call (see [Tools](#tools)). Two cases do reach the caller: a
`GeneratorExit` raised on the event loop (by an async tool, say), which is a known limit, and a
`BaseException` type that the tool defines itself (see [Tools](#tools) for which ones).

A hook that raises is a bug too, and `arun` raises it. So does an `approve` callback that returns
anything but `True`, `False`, an `Approve` or a `Deny`, and an `on_tool_result` hook that returns anything but text or
`None` (both `TypeError`). When `on_tool_result` raises for a side effect that ended, the call still
gets its result: how it ended is known, and only the text is not fit to store. The model reads that
the call is done and that its output was kept back, so it does not make the call again. Left open,
the call would look cut off, and a person would be asked what it did (RT-5). A read-only call does
stay open, and runs again when the run goes on. A call of either kind that returned `StopRun` is
stored with its stop, and `result.error` names the tool instead of the reason, which the hook never
cleaned. Once `on_tool_result` has raised, no other call of the reply starts: its result could not be
cleaned either. The calls that are running end, `arun` raises, and the next `arun` runs the rest. Proof:
"a bug in on_tool_result never turns a known side effect into an unknown outcome, and no later call
starts". An exception from `after_tool`, `on_event` or `on_tool_result` waits
until the turn's other calls have results, so a bug in an observer cuts no side effect off. Every
observer still sees each event: the first exception is raised, and later ones are logged. An `arun`
that goes on with a cut-off reply stores `run_resumed` and the event it comes with, and raises an
exception of `on_event` after both. Proof: "an on_event that raises each time keeps no cut-off run
from going on: what the next process did is stored before the exception reaches its caller". A
`BaseException` stops at once. A journal write that fails ends the `arun` with the journal's error,
its cause kept. Whether the record landed is unknown, so that call writes nothing more, and the
next `arun` reads the log back and carries on. All of this holds as well for the outcome of a
thread left running (see [Tools](#tools)).

### Stopping a run from a hook or a tool

`before_tool` can return a text, which blocks one call, or `StopRun("the desk is closed")`, which ends
the run: no call of the reply starts. A tool can return `StopRun` too, when it finds that nothing after
it may happen: its own result is stored, and no later call starts (read-only calls that run beside it
end and keep their results). A generator can yield it, and ends there, as a function does at its
`return`: `StopRun` is then the whole result. The generator is closed there, so its `finally` blocks
run. If one of them raises, yields again or outlasts the call's deadline, the stop still holds and
the failure is only logged (WARNING). Two cases stay open calls, as for any tool: the caller cancels
the run during that cleanup, or a side effect's cleanup still runs on its thread at the deadline (a
person is asked, unless the thread ends first: then its result is the stop). A `StopRun` inside a
list, a dict, a dataclass or a pydantic model that a tool returns stops the run as well. One inside
an iterator (a `map`, a generator in a list) or an object of another kind is not found, and does
not stop the run: return or yield it by itself. The run ends with `cancelled`, or with `budget` or `error` when
`stop_reason=` says so, and `result.error` is the reason. A hook's stop is a record of its own
(`stop_requested`) and a tool's is in its `tool_finished`, so a crash before `run_finished` loses
neither, and an agent without the hook ends the run too. It comes after a cut-off call (step 4): a
person says first what that call did. `raise_limits=` does not undo it, also when its stop reason is
`budget`. Proof: "StopRun from a hook or a tool ends the run with its reason, and no later call
starts", and for the cleanup "a StopRun that a generator yielded stops the run even when its cleanup
fails, yields again or hangs". (Default taken 2026-12-27, owner to confirm: `cancelled` is the stop
reason unless another is given.)

### Time limits on hooks

A hook that waits for a service that stopped answering would hold the run, and its lease, for ever.
So an async hook, `on_event` and `on_delta` have `hook_timeout_s` (600 seconds) to answer. One that is
cut off counts as one that raised a `TimeoutError`: `arun` raises it, by the rules above, and the run
can be continued at once. `approve` has the same limit, but no answer is not a no: the run pauses with
`needs_approval`, with a WARNING, and a person decides later. A hook that is not async runs on the
event loop, where nothing can cut it off; write one that may wait as `async def`. Proof: "a hook or
approve() that hangs ends in a clear outcome and lets go of the run's lease". (Default taken
2026-12-27, owner to confirm.)

### The context limit

With `Agent(max_context_tokens=...)` the agent works out, before each model call, how many tokens the
request and its reply can hold, and ends the run with `context_full` when that passes the limit: the
model never sees the request, no `model_requested` is written, and the error names the numbers
(L-C10). The reply's part is `max_output_tokens`, since a server counts both together; without that
setting its length is not known and no room is kept (CTX-N2). The request's part is found in this
order (CTX-12, ADR 0011):

1. **A bound.** What the provider counted for the last request, and one token for each byte added
   since; every byte when nothing was counted, or another model answered. A tokenizer that works on
   bytes never makes more. If the request fits by this number, nothing more is asked.
2. **The provider's count.** English counts four times too high by its bytes, so when the bound does
   not fit, a provider that can count is asked (`CountingProvider.count_tokens`):
   `AnthropicProvider` uses the API's free endpoint, `OpenAICompatible(token_counter=)` a function of
   yours. It is asked before a summary is bought for want of room, too. It has 30 seconds
   (`COUNT_TIMEOUT_S`, or `hook_timeout_s` when that is shorter); after that the estimate decides (CTX-N8).
3. **A careful estimate**, when nobody can count: a token for three letters of a plain word, and one
   for every other byte. It is above the real count for text and code, and can be under it for text
   that only looks like words, so the agent says when it sends a request on it, a summary call
   included: one WARNING per `arun`, with the number. Behind a router, where every reply is counted by a
   model of another name, the larger of the last two counts and a quarter more is used when it is lower
   (CTX-N7).

A budget reservation always uses the bound (see
[Budget reservations and crashes](#budget-reservations-and-crashes)).

A server that refuses a request as too long (HTTP 400 or 422 in the wordings of the known servers, or
413) sets `ProviderError.too_long`. The run ends `context_full`, not `error`, and the error says which
settings help. The same request is never sent again (CTX-N1), unless the caller raises
`max_context_tokens` ([Raising a limit](#raising-a-limit)).

A model can also fill its own window in the middle of a reply (Claude's
`model_context_window_exceeded`; finish_reason "context_window"). That run ends `context_full` too, not
`max_tokens`: raising `max_output_tokens` would leave less room, not more (CTX-5). Its text is kept as
`answer`; its whole tool calls run, and the next request, which would hold all of that reply and more,
is not sent. Most OpenAI-compatible servers report a full window as "length", which cannot be told from
the output-token limit, so there it still reads `max_tokens`.
Proof: "a request is sent only when it and the room for its reply fit max_context_tokens: by one
token per byte, by the provider's count, or by a careful estimate that a warning names".

(ADR 0009; default taken 2026-12-26, owner to confirm. The reply's room, the count and the estimate:
ADR 0011, default taken 2026-12-27, owner to confirm.)

### Compaction

With `Agent(max_context_tokens=..., compaction=Compaction())` a run near its limit asks the model for a
summary of its old turns, and goes on with the summary in their place
([ADR 0011](adr/0011-compaction.md); default taken 2026-12-27, owner to confirm). Off by default: a
summary loses detail and costs a call.

- **The log keeps everything.** Only the prompt gets shorter. `result.messages` is still the whole
  conversation, and `result.compactions` holds the summaries. Proof: "compaction shortens the prompt
  and never the log: every turn it summarized is still there, word for word".
- **What is sent** is one user message (the run's input word for word, the summary, and the list of the
  side effects already done, which comes from the log), then the last `keep_turns` turns as they were.
  When those carry signed reasoning, the summary stands for them too: a provider refuses or ignores such
  reasoning behind a history that changed. Calls and their results stay together.
- **Chosen from the log.** When, and up to which turn, follows from the logged token counts and the
  settings, and the summary is a record. So a resumed run builds the same request, even with
  `compaction=` changed or gone. Proof: "after a compaction, a resumed run sends the request the first
  one would have sent, byte for byte".
- **A paid call like any other.** It is written down before it is sent (`compaction_requested`), reserved,
  counted in `cost_usd` and the budget, and has a `chat` span of its own. A crash while it is in the air
  costs one more at most. Nothing in its reply runs. Proof: "a crash at any record of a run that compacts
  does no side effect twice, and pays for at most one summary more".
- **Never a turn that is still open.** Pending calls, approvals and cut-off calls come first in the
  decision order.
- **Taint survives.** The gate reads the log, not the prompt, and a summary written after outside text was
  read is outside text itself.
- **What it hid is not done twice.** When the model asks again for a side effect that was done in a
  turn the summary replaced, and nothing in the prompt shows its result, the call does not run: the
  model reads the earlier result (`tool_finished.repeats` names that call) and that a second ask will
  run. So a repeat on purpose costs one turn, and a refund made again in ignorance is not made. Two
  calls are the same ask unless they give an argument two different values, so a refund with another
  wording in its `note` is another call, and so is every new wording of the task given to an agent that
  runs as a tool. Proof: "a side effect that a summary took out of the
  conversation is not done again before the model has read its earlier result, also when the new call
  leaves out, adds or spells out an argument, and wherever the run crashed" (CTX-N4, CTX-R1; ADR 0011,
  13).
- **One long result is not the end.** When the call for a summary would not fit either, it shows the last results
  cut to their two ends. The log keeps them whole.
- **Nor are many small ones.** When the call for a summary of all but the last turns does not fit, because those
  are smaller than the summary itself, the run asks for one of fewer turns: the most that fit (CTX-R7). Proof:
  "a run that would end for want of room asks for a summary of fewer turns when the call for more does not
  fit, and leaves no turn with signed reasoning behind it".
- **Bounded.** At most 3 calls for a turn, and 3 turns in a row without a summary, and only when the turns it
  replaces are at least twice its largest size. Then the run goes on without one.
  - *While the next request fits*, one reply that is no summary, or one refused call, is enough for this turn.
    Only an outage or a crash is tried again.
  - *When the run would end otherwise*, it asks again after such a reply, within the same 3 calls (CTX-R8). After a
    tool call, the next call allows none. After a summary that was cut off, the next one may be twice as
    long, or as long as the first when that does not fit or the server refuses it. A second one that is cut
    off is the last. A model that declined, or a provider's filter, is not asked again. Each call is
    reserved, in the log and in the cost. If none helps, the run ends `context_full` and says why each
    failed.
  - Proof: "a run that would end for want of room asks for its summary again after a reply that was empty, a
    tool call or cut off, at most 3 times for a turn".
- **Any window.** The largest summary is an eighth of the room the conversation has (the limit less the
  reply's room and the margin) unless it is set, from 256 to 4,000 tokens. Settings that never leave room for a
  summary are a `ConfigError`.
- **No false loop, and no missed one.** Reading the same file again after each summary does not count for the
  loop check; asking again for what is still in the prompt does, and so does a side effect that ran,
  whatever was summarized since. Proof: "after a summary, the same side effect asked for again still counts as
  a loop, and a result that is read again because the summary took it out does not".
- **Measured** with a scripted model, so for the mechanism and not for quality: 800 tool turns, 12 windows
  long, 102 kills, no request refused and nothing done twice (`benchmarks/long_run.py`; ADR 0011 has the
  numbers).

**Settings for an agent that runs long.** All of these are off by default, because each one stops a run,
costs money or changes what the model sees. An agent that works for more than a few dozen turns should set
`max_context_tokens` to the size of the model's window (the server's, if it was started with a smaller
one), `max_output_tokens` so that the reply's room is kept, `compaction=Compaction()` so that a full window
is not the end, `offload_over_chars` (10,000 is a fair start) so that one long tool result does not fill
the window by itself, `max_turns` well above what the job needs (the default is 10), and `budget_usd` with
`prices` so that a run that goes wrong stops spending. Use a journal on disk, or a crash loses all of it.

**What each step costs here.** For each model call the agent builds the whole conversation from the log
and renders it, to check that the request only added to the last one. So its own work per step grows
with the run: about 1 to 2 ms of CPU at turn 100, 3 to 5 at turn 400 and 10 to 17 at turn 1,200 (short
messages, `JsonlJournal`, a busy laptop, 2026-12-27). Opening a run of 1,200 turns again takes about 0.1 s.
That is little next to a model call, which takes a second or more and must be sent the same conversation
anyway, so nothing is kept between steps to save it. It matters when one process drives hundreds of
long runs at once: they share one CPU.

**What stays out.** Sharing context between a parent run and the runs its tools start, the compaction or
context editing that a provider does on its side, and any judgement of how good a summary is (ADR 0011,
"Not goals").

## Settings and the fingerprint

An `Agent`'s settings are fixed once it is made (assigning one raises `AttributeError`). So are its
tools' flags (`requires_approval`, `side_effect`, `idempotent`): they are fixed when a tool is made,
and assigning one raises `AttributeError`.

A run that is continued keeps some settings from its start. The fingerprint covers the model, the
system prompt, the tool schemas and their safety flags, `tool_choice`, `parallel_tool_calls`,
`output_type` and the taint gate's settings (when there is one), so a resume with any of them changed raises `ReplayError`. `run_started` records the
limits (`max_turns`, `budget_usd`, `loop_limit`, `max_context_tokens`, `max_tool_calls`), so a resume
runs under the stricter of those and its own: it can tighten a limit, and only `raise_limits=` loosens
one. It also records `reset_tool_choice`, the rule for
a forced tool choice: `"required"` or a named tool is sent until a reply has called a tool, then
`"auto"`, so the model can answer (HN6; `Agent(reset_tool_choice=False)` keeps forcing it, and such
a run ends only at a limit). The log's value holds on a resume, and a log from before the rule keeps
forcing (ADR 0009; default taken 2026-12-26, owner to confirm). Everything else (prices, `temperature`,
`max_output_tokens`, `reasoning_effort`, `metadata`, `approve`, hooks and callbacks) comes from the
Agent that continues the run.

`run_started.outside_tools` holds the definitions of the agent's MCP tools (name, text, schema,
flags and the fingerprint of what the server sent), so a run can go on under the tools it started
with when only the server changed (see [MCP](#mcp)). It is empty for an agent with no such tool.
How long a tool's receiver remembers a key (`key_valid_s`) is not in the fingerprint: correcting it
must not strand the runs that need the correction.

With `output_type`, the reply's JSON schema is `output_type.model_json_schema()` with
`additionalProperties: false` on every object that lists its properties and sets no rule of its own.
A `dict[str, X]` field keeps its rule, and a free-form dict stays open. `strict` is true only when
every object requires all of its properties and allows no others. A model with an optional field is
sent with `strict=false`; make the field required and nullable to keep strict mode. A reply that
carries refusal text ends `refused`, whatever its finish_reason.

An answer that does not match ends the run with `error`, and `result.answer` keeps its text. With
`Agent(output_retries=1)` it first goes back to the model once, with the fields that are wrong and the
rule each one broke. The message quotes nothing of the answer, which may repeat text from outside, while
the model trusts a user message. It holds only names the schema declares and pydantic's own words for
the rule: a key the schema does not name is `*`, or "an unknown field", and a validator of yours is
"the value does not pass this field's own check", because its message can quote the value. To tell
the model your rule, write it in the field's `description`, which is in the schema it is sent. That is a model call like any
other: it counts for `max_turns` and the budget, and is not made when the run may make no other. The
message is in the log (`answer_rejected`), so a resume sends the same bytes and counts the try. When
the request with that message is too long for `max_context_tokens`, the run ends `context_full`, and
the text is in the log only. Proof: "an answer of the wrong shape goes back to the model at most
output_retries times, and the message quotes none of it". (Off by default; default taken 2026-12-27, owner to confirm.)

## Streaming

With `on_delta=`, the agent asks the provider for a stream (`stream()`) instead of a whole reply
(`complete()`). It hands each piece to the callback as it arrives, as `(run_id, turn, delta)`, where
`delta` is a `TextDelta`, a `ReasoningDelta` or a `ToolCallDelta`.

- Pieces are only shown, never stored. The log keeps the whole reply, exactly as without streaming.
- An exception from the callback is logged at WARNING, with its traceback, and the rest of that
  reply is not shown. The reply itself is kept, because it was paid for.
- The stream is closed on every way out, so its connection is released.
- A stream that ends without the whole reply is a provider bug: `TypeError`, after the request was
  recorded.
- `on_delta` needs a provider that can stream (`StreamingProvider`). Any other provider is a
  `ConfigError` when the Agent is made.

A provider's `stream()` yields text, reasoning and tool-call pieces, then the same `ModelResponse`
that `complete()` returns. It retries only before the first piece, and closes the connection when
the caller stops early.

A `ToolCallDelta` with an id starts a call at its index, and a new id at an index already used
replaces the call there. After a server-side fallback, AnthropicProvider numbers the calls from 0
again, so this does happen. Every consumer of `on_delta` should apply that rule; the
`ToolCallDelta` docstring states it.

## Cache safety

Agents resend the whole conversation every turn. The provider can reuse its KV cache only for an
**exact prefix**: one changed byte early in the prompt and everything after it is recomputed and paid
for again. The model reads, in order: system prompt, tool definitions, the settings that shape the
reply (`tool_choice`, `parallel_tool_calls`, `response_format`, `reasoning_effort`, when any is set),
messages. So (`prompt.py`):

1. The system prompt, the tools and those settings come first and never change during a run, with
   one exception: a forced `tool_choice` becomes `"auto"` after the first tool turn. That is one
   real break, counted as one. Tools are sorted by name.
2. Messages are only appended. This holds by construction, because requests are built from an
   append-only log. A [compaction](#compaction) is the one planned exception: the first request after it
   starts a new history. It is not counted in `prefix_breaks`, has no entry in `prefix_break_causes` and no
   warning; `result.compactions` has one entry for each.
3. It is also checked: each request is rendered as JSON lines in reading order. Call N is
   *cache-safe* when its bytes start with all of call N-1's bytes. After a resume, call N-1 is
   rebuilt from today's agent, which cannot show a schema now written with its keys in another
   order, or another `reasoning_effort`. So call N must also have the prefix hash the log recorded
   for call N-1. `result.prefix_breaks` counts the calls that were not cache-safe. Proof: "each
   request starts with the previous one byte for byte, and each break is counted".
4. Each break says what it was (C-12). `model_responded.prefix_break` keeps the first part of the
   request that changed (`system`, `tools`, `settings` or `history`),
   `result.prefix_break_causes` gives it by call number, and the agent logs one warning per break,
   except for the forced `tool_choice` of rule 1, which is its own doing. After a resume, the part is
   found by hashing: a rebuilt prefix that matches the log's hash under another `reasoning_effort`
   is a settings change; if none does, the way a tool's schema is written changed. With an output
   schema the two kinds of schema cannot be told apart, and the part is `None`.

The check renders keys in the order they are sent, not sorted. The provider receives keys in
insertion order, so a sorted rendering would check a different byte string from the one that
decides the cache: it could hide a real reorder, or flag a harmless one. Sorted ("canonical") JSON
is used only where meaning matters and bytes do not: the configuration fingerprint and loop
detection, where `{"a": 1, "b": 2}` and `{"b": 2, "a": 1}` are the same call.

Tool-call arguments are stored as the exact text the model wrote, never parsed and re-encoded,
because re-encoding can change bytes. Text that cannot be encoded (a lone surrogate from a file
name, a broken escape from a server) is escaped once, at the boundary, so it can break neither the
log nor the next request.

## Memory

`meshloop.memory` gives an agent long-term memory without bending the log or the cache (ADR
0006). A backend implements `Memory`: async `remember(episode, group=, at=, source=, key=)` and
`recall(query, group=, limit=)`, which returns facts with the times they were true.
`InMemoryMemory` is the reference; `GraphitiMemory` adapts graphiti-core 1.x (the `graphiti`
extra, imported lazily).

Recalled text reaches the model only through the log: as the output of a `memory_search` call
(`tool_finished`), or inside `run_started.input`, where `MemoryContext` puts a `<memory>` block
before the question when a run starts. Continuing a run never recalls again, so it sends the
same bytes. `MemoryContext.arun` takes every parameter `Agent.arun` takes and hands each one on
(a test compares the two signatures). The system prompt and tools never change, so the prefix
holds across runs. `memory_add` is a side effect keyed by the call's idempotency key, so on a
backend that drops a repeated key (`idempotent`, as both built-in backends are) a cut-off
write runs again under the same key and is stored once; on Graphiti a keyed write finishes in
its own task even when its caller is cut off, and the retry waits for that same write. The
application binds the group; no tool schema carries one. `remember_run` reads the run with
`Agent.aget`, so it refuses every log the agent refuses, and stores the question and answer of
a run that ended with `answer` as one episode whose source is `meshloop:run/<run_id>`.

A memory outage never makes a run raise. A backend that raises is a tool error that names the
operation and the error's type, never the error's text, and the run goes on: a `memory_add`
whose backend raised is such an error, not an unknown outcome. A backend that hangs is cut off
by the call's deadline. A `memory_search` that times out is a tool error too, but a
`memory_add` that times out may still land, so it is a cut-off side effect like any other: on
an idempotent backend it runs again under the same key, and after `IDEMPOTENT_ATTEMPTS` (3)
starts the run pauses (`outcome_unknown`); on a backend that is not idempotent the run pauses
at once. `MemoryContext` waits at most `recall_timeout_s` and then starts the run with a
recorded block that says memory was unavailable; `strict=True` raises `MemoryBackendError`
(import it from `meshloop.memory`) instead, before the run's first event.

What a backend spends on models to store a fact is the run's money (COST-N3): `Episode.cost_usd` says
it, and `memory_add` reports it, also for a write that failed. `GraphitiMemory(price=...)` works it
out from the tokens Graphiti counted. Without a price it is unknown (`None`), so a run with a budget
ends with `error` after its first save rather than go on uncounted (default taken 2026-12-27, owner
to confirm). Not counted: Graphiti's embeddings and rerankers, which it has no count of, so also what
a recall spends on its query; and a write whose every waiting call was cut off, unless
`memory_tools(add_max_cost_usd=...)` says the most one can cost.

## Tools

`@tool` turns a function into a tool. The schema the model sees comes from the type hints, and the
descriptions from the docstring (`Args:`) of the function, through any `functools.partial`, or of a
callable object's `__call__`, else its class. A tool with no description (no docstring and no
`description=`) is a `ConfigError`. A parameter annotated `ToolContext` is filled in by the agent
(run id, call id, turn, idempotency key, and `attempt`: 1 on a call's first start, 2 on its first
re-run; a hook shown the outcome of an attempt that ran on past its timeout gets that attempt's own
number) and never shown to the model; so is a keyword bound with `functools.partial`.

meshloop does not ask a provider for its strict mode for tools: a non-goal (T-13; default taken
2026-12-27, owner to confirm). Strict mode makes the provider hold the model to the schema while it
writes. It takes only a part of JSON Schema (every property required, no open objects, no defaults),
so most schemas made from Python functions and nearly all of an MCP server's would have to be
rewritten, and each provider draws the line elsewhere. What it would save is a round trip and not a
wrong call: arguments are checked before a call runs, and before a person is asked, and the model
reads what to fix. *Instead*: keep schemas small, use enums, and make every parameter required.

A tool's failure becomes a result the model can read, `Error (<kind>): ...`, and the model can fix
its call. (A side effect's failure does so only when it proves that nothing was done: see
[Side effects and crashes](#side-effects-and-crashes).) That holds for an unknown name, arguments
that do not parse or fit the schema, a timeout,
and any `Exception`, even one whose `str()` raises. The one exception is an agent run as a tool that
is not over: there is no result to read, so the run waits (see
[Agents that call agents](#agents-that-call-agents)). It holds as well for a `SystemExit`,
`KeyboardInterrupt` or `StopIteration` from the tool's own code, and for a `GeneratorExit` from
code that runs on a tool thread (a sync tool, or a generator that a tool returned). Results are
capped at `max_output_chars`, and text that cannot be encoded is escaped.

With `Agent(offload_over_chars=...)` (2,500 or more), a longer successful result is not cut but kept
whole in the log, up to 1,000,000 characters, as `tool_output_stored`, and the model reads a preview:
the first 1,500 characters, the last 500, and a handle (L-C11). The built-in tool `read_result(handle,
offset, limit)`, in the tool list from the first call on, pages the rest back, 8,000 characters at a
time, from the log's fold. It is read-only, and its pages are never stored again.

- `on_tool_result` hooks see the whole text before it is stored, so a secret they take out is on no
  page either.
- Errors are never stored. Nor are the results of a tool whose `max_output_chars` is under 2,500: a
  preview would be longer than what it allows.
- The loop check compares stored texts, not previews: each preview names its own handle, so two
  equal results would look different.
- A crash between the two records loses nothing: the result is written from the log. Proof: "a tool
  result stored whole in the log is read back exactly, and a crash after it is stored never runs
  the tool again".
- A tool of your own named `read_result` is a `ConfigError` while this is on. The tool is part of the
  fingerprint, so a run is not continued by an agent that lacks it; the length is not.

(ADR 0009; default taken 2026-12-26, owner to confirm.)

So a tool's failure does not stop a run, not even a `SystemExit` from a command-line library. A
side effect whose outcome is unknown (one cut off by its timeout, say) is handled another way: it
is run again under the same key, or waits for a person (see
[Side effects and crashes](#side-effects-and-crashes)). Proof: "a tool's failure becomes an error
result the model can read".

Known limit: a `GeneratorExit` raised on the event loop does not become a result. That is one
raised by an async tool, or by an awaitable or async generator that a tool returned. `Toolbox.run`
raises it, and so does `arun`. A `BaseException` type that a tool defines itself is raised in the
same way, wherever the tool runs. That holds unless the type is a subclass of `Exception`,
`SystemExit`, `KeyboardInterrupt`, `StopIteration` or `GeneratorExit`: a subclass is handled like
the type it comes from. So a tool's own subclass of `SystemExit` becomes a result, and its own
subclass of `GeneratorExit` is raised when the tool runs on the event loop.

Arguments are checked as JSON: a key given twice, `NaN`, `Infinity`, or a number too large for a
float (`1e999`, or an integer beyond about 1.8e308) is `bad_arguments`, and a JSON boolean is never
taken as a number (a number sent as a string still is). The boolean check runs before the tool's own
validators, so a `BeforeValidator` written to take JSON `true` for an int never sees it.
A nested pydantic model keeps its own `allow_inf_nan`, which pydantic leaves on: the strings "inf"
and "nan" reach a float field of such a model unless it sets `allow_inf_nan=False`. A schema that is
not strict JSON (a default of inf, say) is a `ConfigError` when the tool is made, and lone surrogates
in a description or a schema are escaped then. A parameter whose default is a `Field()` keeps that
default and its constraints when the docstring describes it too. Where both give a description,
the `Field()`'s own wins (an open question for the owner). The boolean check keeps a parameter's
own bounds and `Strict()`.

The schema, and so `Agent.fingerprint`, is what pydantic builds for the parameters, with three
changes. The first is the escaping of lone surrogates above. pydantic's `title` keywords are
dropped, since the model does not need them. And an array with no `items` schema gets one, since
OpenAI refuses an array without it: a fixed-length tuple's schemas for each position become one
`items` schema (`anyOf` when they differ), and pydantic still checks each position.

Before a tool's error is stored, sent or logged, the secrets in it become `***`
(`meshloop._redact`; ADR 0010, H). In a URL those are the user and password, every query value, the
fragment, and each part of the path that looks generated or follows a word such as `webhook` (a
Telegram bot's token, a Slack webhook's key); the names, the host and the plain parts stay, so the
model can still see what went wrong. So do `Authorization` and `Cookie` headers, `Bearer` values,
`password=` and names like it, private keys, and tokens with a vendor's prefix. These are guesses
from a secret's shape, so they apply to errors, to what a verifier says and to log lines, and never
to the output of a tool that succeeded. They have holes: a password in the middle of a sentence has
no shape. The secrets go before the text is cut (an exception's to 2,000 characters, a
`ToolFailure`'s to the tool's `max_output_chars`), since a cut could leave the start of one that no
rule recognises. Only the first 64 KB of an exception's text are searched (a `ToolFailure`'s: a
million characters, or the tool's `max_output_chars` if that is more), and nothing after that point
is shown, nor the word it falls in. Each rule takes time in proportion to the text, whatever a server put in it: they
run on the event loop, and a slow one would stop every run in the process.

Not redacted by shape: a model provider's error (each provider masks its own key and URL in it).

A secret the app registers (`meshloop.secrets.SecretRegistry`; ADR 0010, I) is masked by its value,
in whatever place and in the usual encodings: in every tool's result and error, a model provider's
error, verdicts and meshloop's own log lines. The `RedactSecrets` hook is needed only with a
toolbox of your own. Its limits are in the module's docstring. `Hooks.on_tool_result` can rewrite any result before it is stored and sent.

The failure of a tool or a verifier is logged as one line, `Type: text`, redacted, with no
traceback, since Python prints WARNING to stderr even when nothing set logging up. The traceback,
redacted the same way, goes to DEBUG only (T-3, SEC-2; default taken 2026-12-26, owner to confirm).
Proof: "a secret in a URL in a tool's error reaches neither the model nor the log", "no part of
a secret at the point where the search of a long error ends is stored, sent or logged", "removing the
secrets from an error takes time in proportion to its length", "a secret in a
verifier's error reaches neither its verdict nor the log" and "a registered secret that a tool
returns or raises never reaches the model, the run's log or meshloop's own log lines".

### Sync tools and their threads

Sync tools run on the tools' own threads (`meshloop-tool-N`), with the caller's context variables,
never on asyncio's default executor. Their result becomes text on the same thread, under the same
timeout. Up to 64 threads run calls within their deadline.

Python cannot stop a thread, so a sync tool that passes its timeout keeps its thread until it
returns, and the process cannot exit before then. Such a thread stops counting against the 64, so
hung calls cannot take the threads of the calls behind them (256 threads in all, at most).

A sync tool's call that could not start within its timeout, because every thread was busy, never
ran: it is a plain `timeout` result, logged at WARNING with the thread counts. A call whose own code
ran but whose result could not be collected in time was cut off: unknown for a side effect. Examples
are a generator an async tool returned, or an awaitable or generator a sync tool returned, still to
be drained when the deadline passed.

A side-effecting call whose thread is left running (a sync tool, or the drain of what an async tool
returned) is recorded (`meshloop.tools.in_flight`) until its thread ends, with the outcome it would
have had on time. A child made by `os.fork()` starts with no threads and no records. The agent
uses the record in this way:

- When the call's deadline passes, the agent stores no result for it.
- Before the agent runs the call again or asks a person about it, it waits for the thread, up to
  the tool's timeout. The one case with no wait is a `before_tool` hook that blocks the re-run: a
  person is asked at once.
- If the thread ends with a known outcome, that outcome is the call's result, and nobody is asked.
  If it ends with its outcome still unknown, the call is handled like any other cut-off call.
- If the thread is still running when the wait ends, the run pauses with `outcome_unknown`, and the
  pause's note says the call is still running in this process. A later `arun` looks again, without
  waiting.

[Side effects and crashes](#side-effects-and-crashes) gives the rest. Network calls are better
written as async tools, which a timeout really cancels.

A side effect that failed without proof that nothing was done has an unknown outcome:
[Side effects and crashes](#side-effects-and-crashes) has the list of proofs.

## Approvals

A tool marked `requires_approval` runs only after a decision. With `Agent(approve=callback)` the
callback decides. Without one, the run pauses with `needs_approval`, and you continue it with
`arun(run_id=..., approvals={call_id: True})`. All approvals of a turn are settled before any call of
that turn runs. A decision is `True`, `False`, `Approve(by="ana")` or `Deny("the most is $100",
retry=True, by="ana")`; anything else is a `TypeError` (a truthy string must not approve a payment).
Repeating a decision as it was is a harmless retry, even on a finished run; changing one raises, and
so does the same answer with another note or name.

- The model reads the note as part of the call's result. `retry=True` tells it to change the call and
  ask again, and the changed call is decided on its own: that is how a person approves "with
  changes". Without it the model is told not to try again, as before.
- `by` is for an audit: it is in the log, and never sent to the model. meshloop does not check it.
- With a taint gate, the note is not marked as outside text, since the model is to follow it. It
  vouches for nothing either: "do not write to eve@..." does not clear eve's address.

Proof: "a person's no reaches the log with its reason and who gave it, and the model reads the
reason".

Each pause ends the log with one `run_paused`, which names the calls that still wait. A resume that
settles only some of them writes another, so a reader sees that the run waits again, and a scan is not
handed it. Asking about a paused run again writes nothing. A log from before this record ends with its
last question, and is read as it always was; the next `arun` adds the record. Proof: "every pause ends
the log with one run_paused, also a second pause of the same turn".

(Default taken 2026-12-27, owner to confirm.)

A decision is an event in **that run's** log, so one run's approval can never be used by another run.
The old platform kept approvals in a process-wide set keyed by tool name, where it could. Here that
class of bug cannot exist, because there is no shared approval state. Proof: "a decision belongs to
one run's log and can be repeated but never changed".

## Side effects and crashes

A side-effecting tool (`side_effect=True`, which `requires_approval` and `idempotent` imply) gets a
`tool_started` record, with an idempotency key, right before it runs. The key is the first 32 hex
digits of the SHA-256 of the JSON array
`["meshloop/idempotency/v1", run_id, nonce, call_id]`. JSON encoding keeps the parts apart, so no two
different `(run_id, call_id)` pairs share a key. The `nonce` is drawn at random when the run starts and
stored in `run_started`, so the key stays the same on resume, while a new run that reuses an old
run id (after its log was deleted) gets new keys. Pass the key to the outside system (an email API's
`Idempotency-Key` header, for example) and a retried send happens once. The key covers re-runs of
the same call. A new call the model makes gets a new key, which is why a side effect that may have
happened is never handed back to the model as an ordinary error (the rule is below). One exception
to the new key: a copy (same tool,
same arguments once parsed) in the same reply of a call to an `idempotent` tool uses the first copy's
key, since the tool declared that a repeat under one key is safe. It starts only after the first copy
has a result, so two attempts never run under one key at once; the fold refuses a log in which one
does (HN1, default taken 2026-12-26, owner to confirm). The fold cannot see how a tool reads its
arguments, so it accepts the key of any earlier call of the reply to the same tool that has a result
(N7); the agent picks the right one. A call that already started keeps the key its log holds, even
when a deploy changed how its arguments are read.

A side-effecting call with `tool_started` but no `tool_finished` was **cut off**, and nobody knows
whether it took effect. A crash, a hard cancel or a timeout stopped it, or it failed and its failure
does not prove that nothing was done. A timeout counts, because a thread cannot be stopped and a
request cannot be unsent. A sync tool's call that never started, because every tool thread was busy,
does not count: it is an ordinary timeout result. Such a call is never run again blindly. Proof: "a
side effect cut off by a crash is never run again blindly".

**When a failed side effect is an ordinary error.** The model answers an ordinary error by calling
again, under a new key. So a side effect's failure is one only when it is known to mean "nothing was
done", and everything else is unknown (RT-1, T-17; default taken 2026-12-27, owner to confirm). The
proofs are listed, and argued one by one, in `meshloop/_outcomes.py`. What a client, a server or an MCP
server says is a proof only for a tool that says that its one act is its last step (below):

| Proof that nothing was done | Unknown |
|---|---|
| the tool says so: `NothingDone`, or a plain `ToolFailure` with nothing unclear behind it | the tool says so: `OutcomeUnknown` |
| | another tool says so, or was refused, which this one had called: it speaks for itself only |
| the request never left: refused, no such host, a connect or pool timeout of a sync client, a proxy or certificate error, `EgressDenied` | a timeout or a dropped connection after it may have left (httpx, urllib, requests, aiohttp, smtplib, sockets) |
| | a connect or pool timeout of an async client (`httpx.AsyncClient`, aiohttp): it looks the same when the tool had sent a request before, by hand, that got no answer |
| an HTTP 4xx, other than those on the right | an HTTP 5xx, a 3xx, and 408, 409, 423, 425 and 499 |
| an SMTP reply that refuses the message | `SMTPServerDisconnected` |
| the system refused one file operation that the tool's own function asked for (`FileNotFoundError`, `PermissionError`...) | a file error out of a helper or a library, which may have sent something and then failed to save the answer, or out of `shutil` and `mkdir(parents=True)`, which do many operations |
| | a request that failed after a redirect, whatever the error: the first server had answered (httpx, requests, aiohttp, urllib, urllib3) |
| | a request that urllib3, or requests through it, had sent before by itself, as urllib3 does with a PUT or DELETE whose answer was lost; and one that the SDK of OpenAI or Anthropic had, as their header says |
| | an exception group: `asyncio.TaskGroup` leaves out the tasks it cancelled, and one of them may have acted |
| an MCP server refused the request before it called the tool | an MCP `isError` result, an internal error, a request for more input, or no readable answer |
| | every other exception: a `ValueError` from a check, a bug in the tool |

- *The tool's own exceptions.* A bug after the charge looks just like a bug before it, and a
  `ValueError` from a check just like one from a reply that cannot be read. So each leaves the outcome
  unknown, wherever it was raised. A check that is meant for the model raises `NothingDone`, or stands in
  the signature (`cents: Annotated[int, Field(gt=0)]`): then the function is not called at all.
- *What the other side says is believed.* A server that acts and then answers 400, or an MCP server that
  acts and then answers "invalid params", is taken at its word. An author who does not trust a server that
  far leaves `acts_last` off, and a person looks.
- *What an author writes.* `raise NothingDone("the card was declined")` when nothing was done, and
  `raise OutcomeUnknown("charged, but the receipt failed")` when something may have been. The log
  line of an unknown outcome names `NothingDone` and `verify=`, and the pause's note says how the
  call failed.
- *A later attempt settles nothing.* The second try of an idempotent call can fail to connect while
  the first had gone through. So from the second start on, only a result or a failure with
  `final=True`, which speaks for every attempt, ends the call.
- *A proof is about one step* (T-22, T-26; default taken 2026-12-30, owner to confirm). A tool that charges
  a card and then gets a 404 from the CRM raises an error that proves that the CRM did nothing, and
  the card is charged. A tool whose one request got the 404 raises the same error. Nothing in it tells
  the two apart; the author can. So `@tool(acts_last=True)` says: the one thing this function does to
  the outside world is its last step, and it tries that once. Of such a tool a refusal, a failed
  connection and an error raised `from` one are ordinary errors, also when a look before the act was
  refused. Of any other they leave the outcome unknown, and the log line names `acts_last=True`.
  - It implies `side_effect`. It makes no proof of an error that is none: a read timeout or a 502 of a
    tool that acts last is still unknown.
  - It is a promise, as `idempotent=True` is, and nobody checks it. It is wrong for a tool that does two
    things, that asks, saves or cleans up something after its act, or that sends again by itself: in a
    loop, with a retry library, or through a client that retries.
  - Tools that call tools: a failure is the word of the innermost one it came through. That one may say
    `NothingDone` for itself, or be refused when it acts last or only reads. Every tool further out must
    have promised to act last. The same goes for the error that an error of the tool's own was raised
    `from`. The traceback says which tools these were: meshloop knows the functions that are tools by
    their code. One function that is two tools has promised only what both say, and so have the tools that
    a factory makes of one inner function, also those that are gone. That can make a run ask, or start an
    idempotent call again, when it need not have. A helper, or a method of another `Tool` that is not its `invoke`, speaks for the tool
    that calls it. Missed are a tool that had
    returned something which failed later (an async generator, a task), and an exception that was
    raised again without its traceback, or by two threads at once: make a new one each time.
  - A decorator is part of the tool that it is around. meshloop finds that tool in the decorator's own
    variables, and in those of the functions it finds there. One that does not use the function it is around at all is taken for a tool as soon as it
    is around one.
  - An agent that waits for a person is no failure, and its caller waits too, with a tool of your own
    between them as well. But such a tool starts again from the top when the run goes on. So every tool
    on the way must say that it may (`idempotent`, `acts_last`, or no side effect), and when yours says
    `acts_last`, so must each one that it called. If one does not, the outcome is unknown. Before, a tool
    that charged a card and then asked an agent charged it again each time somebody looked at the run.
    Proof: "a tool that had acted before the agent it asked waits for a person is not started again: the
    run asks what happened, unless every tool on the way may run twice".
  - That start is one like any other: it is in the log (`tool_started`) before the tool runs, so from
    then on the log no longer says that the call waits. A crash or a lost answer after it is a question
    to a person, the age of the key counts, and an idempotent tool has three tries. Before, the log had
    no such start, and whatever happened after the wait was read as the wait: a tool that charged after
    a person's yes charged once more at each `arun`. While the agent's log says that it still waits for a
    person, or that each agent it waits for does, the tool is not started at all. Only an agent with a
    journal of its own, or one that waits for a person and for an agent at once, has to be asked by the
    tool each time. Proof: "a tool of your own that had waited for an agent goes on with a new
    start in the log, so what it does after the wait is done once: a crash or a lost answer there is a
    question to a person".
  - An idempotent tool is not started again when the failure came out of a tool that it had called, and
    that one may not run twice: a person is asked at once. The failure has to show it. When the other
    tool had ended well and a later step failed, or the error was raised without its cause (`from
    None`), or after a crash or a timeout, the word of the first one counts: it said that all it does
    may be done twice.
  - A tool can ask several agents, one after the other or in an `asyncio.TaskGroup`: a group that
    holds nothing but such waits is a wait. The call then waits for the first of them, and asks the
    others when it goes on. One context (`ctx`) is for one agent. Give each other one a key of its own:
    `dataclasses.replace(ctx, idempotency_key=ctx.idempotency_key + "-b")`.
  - A cancel that comes between a person's yes and that new start is a question to a person too, also
    when the tool acts last and so had done nothing yet.
  - An MCP tool needs no flag: it knows by itself whether the server refused the call, and then it raises
    `NothingDone`. A call is one request; only when the server no longer knows the session, and so did
    not read the call, is it sent again.
  - It is not in a run's fingerprint: it says how a failure is read, so a run goes on after a deploy
    that adds it.
- *No source is read.* meshloop used to work out from a tool's code whether an earlier step can have acted,
  and which exceptions come from checks at the top of the function. Three rounds made the first 3,000
  lines, and a review still found 70 of 182 tools that had acted and were read as refused, and 67 of 173
  harmless ones held up. The second leaked in the same ways. Python's code does not say what it does: a
  property, an operator, a subclass or a list that another thread empties can each send a request.
  ADR 0007, J has the numbers.

  Proof: "a refusal or a failed connection is an ordinary error of a side effect only when the tool says
  that its one act is its last step (acts_last=True); of any other tool it leaves the outcome unknown,
  however the tool is written".
- `memory_add` is the one tool of meshloop's own that ends its call though the fact may have been
  saved: a fact stored twice costs less than a run that stops (ADR 0006, section 6).

Read-only tools are not affected: any failure of theirs is an ordinary error. Proof: "a side effect
that fails without proof that nothing was done is never handed to the model as an ordinary error".
What only looks like a proof has a claim of its own. Proof: "a request that failed after a redirect
or that its SDK had sent before, a group of failed tasks, and a file error that is not about one
operation of the tool's own are not read as proof that nothing was done".

What happens to a cut-off call:

- A tool marked `idempotent=True` says the outside system drops a repeat of the same key. A cut-off
  call is run again, with the same key, up to `IDEMPOTENT_ATTEMPTS` (3) starts. Each start is a
  `tool_started` event, so the count survives the crashes it counts. After that, something is wrong
  that a retry will not fix, and the run pauses. For a call that runs an agent only the starts since
  the agent last got something done count (see [Agents that call agents](#agents-that-call-agents)).
  - Its key has a lifetime (RT-2). A receiver forgets keys: Stripe after 24 hours at the earliest,
    and a repeat after that is a second charge. `key_valid_s=` says how long this one remembers. A
    call is run again only if its first start, plus the tool's timeout, lies inside that time;
    otherwise the run pauses and a person says what the call did. The default is 24 hours, the
    shortest promise common among such APIs, so a tool that says nothing is safe with most of them
    (default taken 2026-12-27, owner to confirm). `key_valid_s=None` is for a receiver that never
    forgets: a unique column in your own database, or a run id made from the key
    (`Agent.as_tool` sets it). A tool's check is asked before the person is, as for any call that
    was cut off. The age is counted
    from the first start, since that is when the receiver first saw the key, and by the clock that
    wrote the log: a start whose time the log does not hold counts as too old, and so does one that
    lies as far in the future. A copy of an earlier call (above) whose shared key is too old is
    refused, and the model reads that the first copy has its result. Proof: "a cut-off call is not
    run again once its receiver may have forgotten the call's idempotency key: the run asks a person
    instead".
  - An attempt still running in this process (a sync tool past its timeout) is waited for first, up
    to the tool's timeout. If it ends with a known outcome, that outcome is the result. If it ends
    with its outcome still unknown, the call is run again as usual. If it is still running when
    the wait ends, the run pauses with `outcome_unknown`, and the note says the call is still
    running here; no second attempt is started or scheduled. So two attempts of one call never run
    at once.
  - A re-run of a call that this `arun` already started waits first: 0.5 s, then twice as long
    each time up to 30 s, less up to half of it as jitter. A call that an earlier `arun` started,
    in this process or another, is run again without that wait. A tool should raise
    `OutcomeUnknown` for a 409 "key in use".
  - A waiting stop (steps 5 to 7 of [the decision order](#the-decision-order): a budget whose
    spend is unknown, a cancel, a spent budget), or a `before_tool` hook that blocks the re-run,
    pauses the call for a person instead.
- Any other side effect pauses the run. The run writes `outcome_requested` and stops with
  `outcome_unknown`. A person checks the outside system and continues with
  `arun(run_id=..., outcomes={call_id: "Sent: message id 4711"})`. That text becomes the call's
  result (a `tool_finished` marked `reported=True`), and it is what the model reads.
  - Sending the same report again is a harmless retry, even on a finished run; a different text
    raises `ValueError`.
  - `outcome_requested.note` says why a person is asked when the pause alone does not: the call is
    still running in this process, its thread ended after its timeout with the outcome still
    unknown, its retries are used up, its key may be forgotten, the run is stopping, or a hook
    blocked its re-run. It also says how the last attempt failed, when this process saw it.
  - A call whose thread is still running in this process is waited for first, as above. If the
    thread ends with a known outcome, that outcome is the result, and the run does not pause for
    the call. While the thread still runs, a report raises `ValueError`. Once the thread ends with
    a known outcome, that outcome is recorded, and the report is not used. If the thread ended
    with its outcome still unknown, the report is the result.

Read-only calls are simply run again. The rules are part of the fingerprint (`requires_approval`,
`side_effect`, `idempotent` for every tool), so a deploy that changes them cannot continue a run
that started under the old ones: it gets `ReplayError` instead of, say, re-running a cut-off call
that a new flag calls read-only. Within a process they cannot drift either: a tool's flags are fixed
when it is made, so an agent always acts on the rules its fingerprint records.

The receiving system is the last line of defence. When it honours the idempotency key, even a
retried send is delivered once.

### A check for a side effect

Often the outside system can answer what a person would look up: is there a message with this key, a
charge for this order? `tool(verify=check)` takes that question as a function (`meshloop.verify`): it
gets the call's arguments and context and says `happened(text)`, `did_not_happen(text)` or
`still_unknown(text)`. The agent asks it at two moments, and stores what it said with the call:

| The tool | The check says | What the call's result is |
|---|---|---|
| returned | happened, or still unknown | the tool's result, with the verdict beside it |
| returned | did not happen | none: they disagree, so a person is asked, and told what both said |
| failed | happened | the check's text: the model must not do it again |
| failed | did not happen, or still unknown | the tool's error, with the verdict beside it |
| was cut off | happened | the check's text |
| was cut off | did not happen | `Error (did_not_happen): ...`, so the model may ask for it again |
| was cut off | still unknown | none: a person is asked, and told what the check saw |

- A verdict is stored in the same record as the result (`tool_finished.verdict`, `verdict_note`, and
  `verified` when the text is the check's and not the tool's), and a check that cannot tell in the
  person's question. So a resume never asks the check again about a call that has an answer. A result
  kept whole (`tool_output_stored`) carries the verdict too, so a crash between its two records loses
  nothing.
- No check is asked while an attempt of the call still runs in this process (a sync tool that ran
  past its timeout: Python cannot stop its thread). "No charge yet" would make the model charge
  again, beside a thread that is about to. The run pauses instead, also when a hook blocks the retry.
  Once the thread has ended, its own outcome is the result, and the check is asked about that.
- The check's words can quote what the tool's result quotes. So they go through the `on_tool_result`
  hooks as well before they are stored, as the result, beside it or in a question to a person. For a
  tool with a check such a hook is therefore called twice. When it raises on the check's words, the
  verdict is stored without them.
- A run that is cancelled while the check looks still stores what the tool returned, with the verdict
  `still_unknown`. After a failure it stores nothing, and the next worker asks the check. A process
  that is killed during the check stores nothing in either case: the call is then a cut-off one, the
  check is asked again, and when it cannot tell, a person is asked who does not read that the tool
  had returned. So keep a check short (it may take as long as the tool's timeout), and let it only
  read, since it can be asked twice.
- "I did not find it" is not "it did not happen". A message can still be on its way. A check that
  says `did_not_happen` too early makes the model send it twice, and no code here can see that. Say
  it only when the outside system refused the call, or when it can no longer arrive.
- A check that raises, or runs past the tool's timeout, has said `still_unknown`. It never fails a run.
- An idempotent tool that was cut off is still run again under its key, as before. Its check is asked
  once that attempt ends, or when its starts are used up.
- It costs one lookup for each side effect. The check is not part of the fingerprint: adding one
  helps the runs that are already open.

Proofs: "a side effect whose tool has a check is checked after it ran and before a person is asked,
and a call whose verdict is in the log is never checked or run again", and "a check is never asked
while an attempt of its call still runs in this process, and where a tool and its check disagree a
person decides".

## Agents that call agents

`agent.as_tool(name, description)` is a tool of another agent (`_subagent.py`). Its one argument,
`input`, is the task, and the answer is its result. (Every default in this section was taken
2026-12-27, owner to confirm.)

**One run per call.** The child's run id is the call's idempotency key. That key is the same whenever
the call runs again, after a crash, a pause or a poll, so the call goes on with the run it started.
The child's log holds what it did, so nothing has to be guessed. The tool is a side effect exactly
when a tool of the child is one, and is then idempotent. An agent that only reads is a read-only
tool, and several of them run together. Proof: "an agent run as a tool does its work once: a pause,
an outage, a crash or a failure of its run never starts a second one".

A child's run ends the call in one of these ways:

- **It answered.** The answer is the result.
- **It waits**, for an approval, for a person to say what a cut-off call did, or for its provider.
  There is no result. The parent writes one `children_waiting` record and stops with the child's own
  stop reason, and `RunResult.waiting_children` names the run. Someone continues the child with its
  agent, then the parent, which reads how the child ended. A person never types what the child's log
  already says, or will say: as long as the child's run is open, a report about the call
  (`outcomes=`) is a `ValueError` that names the run. "It did not pay" can be true now and false a
  moment later, since a scan goes on with the child. Continue the child, or cancel it. A poll that
  finds nothing new writes nothing, and is not counted as a start of the call. A tool of your own
  that had asked an agent does go on with a new start ([Side effects](#side-effects-and-crashes)).
  Several children can wait at once: a person's answer comes before a provider's return.
- **It used up what the parent gave it** of the parent's budget. There is no result either. The call
  stays open, and the parent goes on with the same run once it has more to give (see **Money**).
- **It ended without an answer** (a limit of its own, an error, a refusal). The model reads an
  error, with the side effects the child had already done and their results. A model often reads an
  error as "try again", and a new call is a new run, so after a child that had acted
  (`partly_done`) every later call of that tool in the run waits for a person. Only an agent run as
  a tool can say that it had done nothing. When a side effect of the child is any other tool, its
  error counts as "it may have acted", also when that tool runs an agent itself and reports its cost.
- **Going on with it raised.** Somebody else drives it (`RunBusyError`), its log cannot be read or
  written, or a deploy changed the agent (`ReplayError`). `arun` of the parent raises the same
  exception, and both runs stay open. As an error result, the model would have asked for the work
  again. If the child's journal answers that the run never got as far as its first record, no wait
  is stored, and the next `arun` starts it.

If the child's log is gone while the parent's says that it was there, a child with side effects is not started
again: the parent asks a person. An agent that keeps its log cannot use one that keeps its runs in
memory (`ConfigError`).

A process can also die after the parent's `tool_started` and before the child's first record. The
journal then has no such run, and the parent's log does not say that there was one. When the parent
goes on, it starts the child. When it has to stop instead, nobody is asked, if parent and child
share one journal:

- The child's run is begun as one that may not act, and ended, under its own lease. At a cancel, or
  a stop by a hook, it ends as `cancelled`, and the call gets that as its result. At a spent budget
  it ends at its budget, the call stays open (a `children_waiting` record with the note "it has not
  started yet"), and a raise of the parent's budget lets the child go on. Either way it costs
  nothing. Like any run that has begun, it goes on only with the settings it began with, so a deploy
  that changes the child before the raise strands it (`deploy_check` lists only open runs, and this
  one has ended).
- The process that wrote `tool_started` may be frozen and not dead (a paused machine). It can wake
  up long after its lease was taken, and it would start the child then. Now it finds a run that is
  over. Without this the parent's log said that nothing was done, and the child paid the bill a
  moment later. That process may also think that there is money left for the child, from before the
  stop. So a child gets more only from a parent whose log says that it waits for it.
- One record is enough. The child's `run_started` has a share of $0 (`share_usd`), which no other
  run ever has, and whoever goes on with such a run ends it before anything else. So a crash, or a
  refused write, between the two records leaves nothing that a scan could drive into acting: the
  next `arun` of the parent, or the next scan, ends the child and then the parent. When the first
  version was cut off there, it left a run like any other. A person was asked, and the next scan
  went on with the child, which paid after the stop. A write that fails is raised, and the parent
  stays open.
- Only the parent can take that mark away, by giving the child something. A person who raises the
  limits of the child itself (`raise_limits=`) does not: the child ends all the same.
- A stop that is no spent budget also ends a child that has begun and had no reply yet, and one that
  only ran short of money: a process that had raised the budget could still open its run again.
- **The log decides whether the parent was stopped.** Two workers can have different budgets, and the
  run none in its log. When the one whose budget is spent dies before the parent's `run_finished`, no
  log says that the parent has ended, so a worker without a budget goes on with it: it stores that
  the parent waits for the child, and lets the child go on, whichever record was the last. Before, it
  told the model that the child had "ended with budget", which no log of the parent said, and the
  work was not done. Once the end is stored, every worker returns it, and only a raise opens it. (Not
  so for a budget whose spend is unknown: that worker ends the child for good first, so after a death
  there the model of the next one reads that the child was cancelled and did nothing.)

"No such run" proves nothing when the child has a journal of its own. That one may be lost while the
parent's is kept, as when it was on the disk of a pod, and the child may have paid before. So a person
is asked then, at a cancel and at a spent budget. Two journal objects count as one journal when both
are meshloop's own and name one directory, one database file, or one schema and tenant with the same
connection string (`journal.same_store`). In any other case they count as two. A log that somebody
deleted from a shared journal is not noticed. And a parent that does not stop starts the child
again, also one whose own journal was lost after it had paid: give both agents one journal.

A person is also asked when the journal cannot be read, when another process holds the lease of the
child's run at that moment (the next `arun` settles it, without an answer), when a hook blocks the
call, and after three starts in a row that got nothing done (see below). An agent that only
reads leaves no `tool_started`: a frozen process can still start one after a stop, and that costs
money but does nothing. A process can also be frozen just before it lets a child go on that was kept
from acting: it had raised the budget, or has none. Another one ends the parent at its budget
meanwhile, and writes two more records to the child's log before that. So the first process either
reads that the parent has ended, which it looks up before it gives anything, or the journal refuses
what it writes to the child. When those records cannot be written, because the first process still
has the lease of the child's run, or for any other reason, the parent does not end: its `arun`
raises (`RunBusyError` for the lease) and it stays open, for the next `arun` or scan to try again. A
child that this version of the program cannot go on with, after a deploy that changed it, keeps its
parent open in this way until the old version goes on with it or a cancel ends it. A raise of the
budget does not help: the child still refuses the changed agent (`ReplayError`). Only two processes
that go on with one parent at the same moment, both without a lease, could still pass each other
between these steps. Proofs: "nobody is asked what an agent run as a tool did when the journal it
shares with the calling run says that its run never began and the calling run stops: after a raise
of the budget it starts, and a cancel ends it. With a journal of its own a person is asked", "a
cancel, a hook that stops the calling run, or its spent budget keeps an agent run as a tool, one
that acts and shares the journal, from beginning later: a process that was only frozen, and wakes up
to start it, finds a run that is over and does nothing", and "when a run stops before an agent it
runs has begun, a crash or a refused write at any point of the stop leaves no agent that may act:
neither a scan nor an arun of that agent makes it act, and nobody is asked", and "a stop counts only
once a log says so: when a worker with a spent budget dies while it stops a run, a worker without a
budget goes on with that run and its agent, and once the end is stored none does".

An agent can be cut off many times and be healthy: a worker is stopped at each deploy, say. So a start
after which the child got something done does not count toward the three. The child's log tells, and
the logs of its own agents: a reply, a result or a person's part, what also starts the count of a
scan's pickups again. Those logs and the parent's are compared by the times of their records. When that
says nothing (a log cannot be read, or holds a time that is still to come), every start counts. An
agent that kills its process each time and gets nowhere is stopped after three starts, as any other
tool. That holds when only scans go on with the run too: before one sets it aside, it lets it ask the
person. An agent that only reads leaves no start in the log, so nobody can be asked about it: a scan
sets such a run aside, with a WARNING, and it stays open with `stop_reason` None.
`recovery.set_aside(journal)` lists it. Even then nobody has to answer: scans go on with the child as a run of its own, and once it has
ended, with the parent, which reads the result there. Proof: "an agent run as a tool that gets
something done between two deaths of its process is started again however often they come, and a
person is asked once 3 starts in a row got nothing done".

A cancel can die before it reaches the child, or find that somebody else drives it. The parent's log
says `cancel_requested` then, and the child's says nothing. When a person had been asked about the
call, a scan goes on with the child as with a run of its own, and it paid. So a run that another one
started, and that goes on by itself (a scan, or an `arun` without `parent=`), reads the log of the
run that called it before each step, and of the run above that. If one of them was cancelled, it
ends as `cancelled`. The agents that it runs, however deep, ask the same question before each of
their steps: the run hands it down with the call (`ToolContext._stopped`), and no log gets a new
record for it. That is one read of each log above for a step, and none at all when the run at the
top drives the others, since its `cancel` reaches them then. A step that is at work when the cancel
is stored goes on to its end: a model call is paid for. So is every tool call of one reply, also
those that had not started when the cancel was stored: the log is not read again between them. A
tool of your own can start an agent with a copy of its context (`pickle`, so another process). A
copy holds no check, so that agent reads the logs above it by itself, as one does that goes on
alone. When such a log cannot be read, the run does not go on, and stays open. A parent with a
journal of its own is not seen. Proof: "once a cancel is in a run's log, an agent below it that goes
on by itself, by a scan or by an arun of its own, and every agent that this one runs, end before
their next step, also when the cancel died before it reached them".

A cancel of the parent reaches the child and ends it, also when the parent goes on after a crash. A
call to a child that only reads leaves nothing in the parent's log until it ends, so the parent looks
in the child's: otherwise that run stayed open, a scan went on with it, and what it had spent was in
no total. When a child cannot end (a side effect of its own that nobody has checked), the parent asks
a person too, and names the child's run. Once that has ended, its log is the result, whatever a person
reports. One that only reads and that another caller drives at that moment is not waited for: the
parent ends, with what the child had spent by then. Proof: "a cancel after a crash ends the agents
that a run had started, those that only read too, and the run's cost holds what they had spent".

There is no timeout around the child: its own limits, and the timeouts of its tools and its
provider, bound its run.

**Money.** The child's cost, whether its run is over or not, is part of the parent's `cost_usd` and
counts in its budget. It is stored as the child's total so far (`child_run_id` on the record), and a
later total replaces it, so nothing is counted twice. The child starts with the smaller of its own
budget and what the parent has left. With nothing left, it does not start. Proof: "what an agent run
as a tool spends counts in the budget of the run that called it, however its run ends".

Agents that run side by side get an equal share each (`run_started.share_usd`), and a stricter rule.
A run alone makes a call while its spend is under its budget, so its last call may pass it. Eight
agents under that rule passed the parent's budget eight times (COST-N4). So an agent with a share
makes no model call, and starts no tool with a `max_cost_usd`, whose worst case could take it past
that share. It ends with `budget` instead (step 9b). A share can be too small for a call that the
budget has room for, so that is not its end: when the others are done, the parent goes on with one
such run at a time, and gives it all that is left, now under the rule of a run alone. That can be
less than its share was, when the others spent the rest. So the work is done as far as the money goes,
and only the last call can pass the budget. An agent with a share hands on parts of that share, under
the same rule, also to one agent alone; when such an agent needs more, it ends with `budget` itself,
and the parent sees to it.

The rule of a run alone is safe only while nobody else can spend. An agent that waits for a person
can: that person may go on with its run at any time. So it keeps what is left of its share
(`WaitingChild.holds_usd`), and until it is done the parent starts no other call of that reply and
goes on with none that ran short. This holds work back that would often have fitted. The first
version let the others go on with the money that nobody held, and each of them passed it by a call
while the next one still had its whole share: 8 calls too many with eight agents that waited.

Calls of the same reply that say their most (`max_cost_usd`) run before its agents, which then share
what is left. Side by side, each side was given the whole budget: a run spent $2.05 of $1.00. The
price is that the agents wait for those calls. Tools that do not say their most still run beside the
agents, and what they cost comes on top.

A process can die while agents run side by side. The parent's log then does not say which of them had
used its share up, nor what the others still hold: shared out again, one crash took a run of $1.00 to
$1.25. The log can also say something that is no longer so: a person went on with an agent meanwhile,
or a raise had reached it as the process died. So an `arun` that takes up a reply with calls still
open reads the logs of that reply's agents, writes down how each stands (`tool_spent`,
`children_waiting`), and goes on with the open ones before any other call of the reply. It does so
once, before it shares a budget out between several calls, and before it ends the run with calls
open: what the agents spent may be what ends it, and an agent that still holds money, or has its
answer, means that it is not the end. It reads them after a pause as well as after a crash, since the
log does not say which it was, and writes nothing when they stand as the log says. Within one `arun`
they are read for this again only when it ends with an agent that still waits, or whose answer is not
in the log yet. When one of those logs cannot be read, the run fails with that error before it has started anything. A replay reads no
agent's log: it takes what was noted from the log it replays.

The log of an agent can be behind too, when it had handed work on to agents of its own as the process
died. One that goes on reads their logs itself. But a run that ends goes on with none of them, so it
reads down to the last one, and its cost counts what each has spent. Before, a run that a read had
taken over its budget said $0.168 when $0.198 was spent. While such a run is only paused or cut off,
its cost can still be too low, until the next `arun`.

A call to an agent that only reads is not in the caller's log until it ends. When a hook blocks such a
call after a crash, the caller looks in the agent's journal first: it ends a run that is there, so that
no scan goes on with it, and counts what it cost, next to the result `blocked`. A run that ends at its
budget counts an agent whose answer the crash had kept out of its log in the same way.

Proof: "a run that goes on after a crash counts what its agents and theirs had spent, also when the
process died before the log above them said so, and when their call then ends without running".

A second call for the same task to an agent that acts shares the run of the first, so it holds no
share of its own. When the share of that run was too small, both calls go on together, last.

Proof: "agents that run side by side together pass the budget of the run that called them by at most
one model call, as one agent alone would". One model call means all its attempts: a share must have
room for `1 + max_retries` of them. Both built-in providers say theirs. A provider that retries and
has no `max_retries` counts as one that does not, and then the attempts after the first one come on
top, for each agent. And: "an agent that waits for a person keeps what is left of its share, and no
other call of that reply starts or goes on until it is done, so agents that wait add nothing to that
one call". And: "a process that dies while agents run side by side has their shares given out once:
the next one goes on with what each of them holds by its own log, before any other call of that
reply". A model call whose worst case nobody knows (no price, or no `max_output_tokens`) follows
the rule of a run alone: agents side by side can then each pass the budget by one such call, and the
Agent warns of that when it is made. What a person gives an agent's open run by hand
(`raise_limits=`) replaces its share, and is that person's decision: the parent counts it, and does
not bound it.

When the parent has nothing left either, it ends with `budget`, and its log keeps those calls open:
`waiting_children` names them, with the reason `budget`. A raise of the parent's budget goes on with
the same runs. It is written into each child's log (`limits_raised` with `by_parent`), so it holds
whoever continues the child, and it also reaches a child that waits for a person. The child's own
`budget_usd` stays the most it can get. A child's run that has ended refuses `raise_limits=` from
anyone but its parent: raised by itself, one paid an invoice that its parent had already given to
somebody else. While it is open, a person may raise it.

`budget_usd` is the one limit that covers the tree. `max_turns`, `max_tool_calls`, `loop_limit` and
`max_context_tokens` are each agent's own, a non-goal (HL-9): they stop a loop that has gone wrong, and
a loop is one agent's. `max_tool_calls=5` of a caller says how often its own model may call; counted
over the tree, it would end the caller for work it had asked for once. *Instead*: set them on each agent.

**Outside text.** The parent's model may have read a stranger's text before it wrote the task: a
result, a marked part of its input, or what an untrusted MCP server says of its tools, which stands
in front of it from the first turn (SEC-24; default taken 2026-12-27, owner to confirm). The task
then counts as outside text for the child (`run_started.outside`, source `"parent"`), so a
`TaintGate` of the child asks as it would have asked the parent, also when the parent has no gate.
The model of the child reads the task without marks: the note on marked text says to follow nothing
in it, and a task is there to be followed. The price is that the child's gate also asks about a
value the user had typed to the parent, since nobody can tell from the task which is which.
`TaintGate(trusted_sources=["parent"])` turns this off, for the task alone: what `MemoryContext`
recalled for the child keeps its own source, `"memory"`. Proofs: "outside text that one agent read
still stops a side effect of the agent it hands a task to, until a person decides", and "a task handed
to another agent counts as outside text there once an untrusted MCP server's descriptions stood in
front of the agent that wrote it".

A caller marks its own input in the same way: `arun(["Answer this:\n", Outside(email, "email")])`.
The parts are joined as they are. The log keeps the text and the place of each marked part, and a
resume with other parts marked is a `ReplayError`. The model reads one text, so the gate also finds a
value that begins in one part and ends in the next, or in the typed text that touches it.

`arun(parent=ctx)` gives a tool of your own the parent's run id, the budget and the outside text. The
rest (the cost, what to do with a pause) is then up to that tool. A person's report about its call
counts even while the run it started is open, since only the tool knows what it makes of that run; a
WARNING names the run.

What this does not do:

- A model that asks for the work through another tool, or in words that a different agent acts on,
  is not stopped. The guard is per tool name.
- The calls of one reply were all asked for before any of them failed, so a failed child does not
  hold back a second hand-over of the same reply.
- A tool of your own that runs an agent with `arun(parent=ctx)` gets all that is left, not a share,
  also when several of its calls run at once. Give the inner agents a `budget_usd`, or the tool a
  `max_cost_usd`.

## MCP

`meshloop.mcp.MCPClient` turns the tools of any MCP server into meshloop tools, over stdio or
Streamable HTTP, in both protocol eras: 2026-07-28 (stateless, `server/discover`) and 2024-11-05 to
2025-11-25 (`initialize`). It adds no dependency (asyncio and httpx only), and `import meshloop`
does not load it. Each tool is an `MCPTool`, a `Tool` like any other: its name is
`<server>__<tool>`, and a call takes the usual path (approval, timeout, output cap, the crash
rules). Its schema is the server's `inputSchema` as written, with only a missing root
`"type": "object"` added. A schema JSON cannot carry (NaN, an infinity, a lone surrogate), or one
too deep or too long, leaves that one tool out: the server's other tools still work, and the model
sees each schema only as the server wrote it.

Arguments are checked against the `inputSchema` before a call is sent, and a structured result
against the `outputSchema` before the model reads it (T-4; on by default, `check_schemas=False`
leaves both to the server). Wrong arguments are `bad_arguments`, and nothing is sent. A wrong result
is an `exception` that keeps what the tool returned: the server answered, so the outcome of a side
effect is known, the run does not pause, and the text tells the model not to repeat it. The checker
(`mcp/_schema.py`) reports only what is surely wrong, so what it does not check (`format`,
`unevaluatedProperties`, a `$ref` to another document, a pattern outside a short grammar, or
one of the few texts that engines read apart, such as one with a last newline) never refuses a call the server would take. Its work is bounded, since the
server writes the schema, and a pattern is judged only when each of its characters is known and
counted: arguments that would need more are not sent, and a result that would need more, or whose
schema is past the size bounds, is passed on with a first line that says it was not checked. A tool
whose own schema is not valid JSON Schema is listed, and every call to it is refused as `blocked`;
the model reads that the schema is invalid, and only a person reads where (default taken 2026-12-26, owner to confirm). Proof: "an MCP call whose arguments do
not match the tool's schema is never sent, and a structured result that does not match reaches the
model as an error".

`MCPTool.fingerprint` is a SHA-256 of the tool's name, title, description, schemas and annotations,
as the server sent them. With `pins={name: fingerprint}`, a tool that changed since a person read it
is listed under its name with none of the server's new text, and every call to it is refused until
the new fingerprint is pinned; a tool with no pin is left out. The comparison is part of sending the
call, on the connection and in the session it goes out on: when the server says its tools changed,
was started again, or forgot its HTTP session (it was deployed again), they are listed again first
(and once more if it says so during that),
and a call that is sent again in a new session, or whose `auth` took long enough for either to happen,
is compared again. The client counts the sessions it
opened, because the server chooses a session's id and may give the same one again. Pins are opt-in.

The client can only refuse a change that it can see. A server can change a tool in the middle of a
run, and keep quiet about it: over modern HTTP there is no session whose end would show it. So the
claim is about what the client has seen. It looks whenever it lists the tools: on `tools()`, and
with pins also before a call that follows a sign of a change, or before every call with
`check_pins_each_call=True`: one more request each time, so it is off by default (T-20; default taken
2026-12-27, owner to confirm). A tool that changed without being
announced is a WARNING naming it, pinned or not; an announced change of an unpinned tool is an INFO
line, and the tool is used as it is (T-20; default taken 2026-12-27, owner to confirm). Proof: "once
the client has seen that a pinned MCP tool changed, it is never called, and its new text never
reaches the model".

When the server is deployed again while a run waits for an approval, the agent made after that has
other tools, and nobody can start the old release of somebody else's server. So the run goes on
under the tools it started with, which `run_started.outside_tools` holds: a tool that is the same is
called as before; every call to one that changed or is gone, an approved one too, ends with a
`blocked` result that says that the server changed it, and nothing is sent; one that the server
added is not offered. The model sees the list it saw before, byte for byte, so for the taint gate a
description that a stranger wrote stays outside text, whatever the server did to the tool since: a
server cannot switch the gate off by changing its own tool (SEC-23). Whether the server is trusted is
what the application says today (default taken 2026-12-27, owner to confirm); when two clients have
one name, only if it trusts both. A server that offers no tool at all looks like one that you dropped:
the resume fails, says so, and works once a tool is offered again. Proof: "the description
that a waiting run started with stays outside text for the taint gate when its MCP server changes or
removes that tool". A change of your own (a
policy, the prompt, a local tool) is still a `ReplayError`, and so is an agent without the server,
or one that leaves out or renames a tool that the server still offers: `scan` never gives it the
run, and `deploy_check` lists the run. An agent whose configuration is exactly the run's comes
first, wherever it stands in the list. A server is known by its client's `name` and by its tools,
so one that has none left reads as dropped. A log written before this field behaves as it did
(default taken 2026-12-27, owner to confirm). The price is the size of the definitions in each
run's log.

The server's annotations set the flags from the safe side, and only for a server created with
`trusted=True`: from any other, every tool reads as if it had no annotations (T-1; default taken
2026-12-26, owner to confirm). A tool has side effects unless `readOnlyHint` is true, needs approval
unless `destructiveHint` is false, and is idempotent when `idempotentHint` is true. A `ToolPolicy`
overrides any flag, per tool or for the whole server. As for every tool, the flags are passed to
`Tool.__init__` and fixed from then on.

Every failure says whether the request may have reached the server (`MCPConnectionError.sent`); an
HTTP 5xx counts as reached whatever its body says, unless the body answers that very request. The
client never sends again a `tools/call` that may have left. An answer that says "error" does not say
that nothing was done: an `isError` result or an internal error can come after the charge. For a
side effect it is unknown too, unless the error's code says that the request was refused before the
tool was called, or `ToolPolicy(errors_are_final=True)` says that this tool's errors mean that
nothing was done (T-17). When no readable answer comes back (the
connection broke, the answer cannot be read, or meshloop failed after sending), it cuts the call off
by the rule every tool follows (`meshloop.tools.cut_off`). For a side effect that is
`OutcomeUnknown`, so the run pauses with `outcome_unknown`, unless the tool is idempotent: then the
agent runs it again under the same key. The same holds when the tool's `timeout_s` runs out after
the request left. A cancelled run leaves the call open, as a crash does. The key travels in
`_meta["meshloop/idempotency-key"]`; the attempt number does not, so every attempt is the very same
request.

The client masks its own credentials in everything a server sends that is stored, shown to the model
or exported: successful results, structured or not, as well as errors, descriptions and schemas
(T-18). A credential is a value that the client was given and whose name says so (`API_KEY`,
`Authorization`), or that looks random, of 8 characters or more, in the usual encodings; an env
value such as `production` is left alone. A part of it that a server may quote alone counts too: one
cookie of a `Cookie` header, the token in `Token token="..."`, the secret of `user:secret`. The rest
of such a value is not masked in a result: the words a signed header is written in (`username`,
`content-type`), its settings (`algorithm=`, `nc=`), and a cookie of ordinary words, such as
`env=production`, unless its name says that it holds a session. What `auth=` adds is judged by the
same rule. An error still hides every word of it. Two keys of one object that are both masked stay
two keys (`***` and `*** (2)`), so no value is lost. Not covered: a secret in the server's command line, and one that the client was never given. A name can
also mislead: the value of `AUTH_MODE` is masked for nothing, while `PWD`, `PRIMARY_KEY` and the
path of a key file are known to be innocent.

A stdio server gets only the variables you pass plus a short allowlist, runs in its own process
group, and is stopped with end of input, then SIGTERM, then SIGKILL; when it exits for any reason,
what is left of its group is stopped too, so helpers it started do not outlive it. Over HTTP,
`StreamableHTTP(auth=...)` takes an `httpx.Auth` for a token that is refreshed. It may have a request
sent again only after a 401, 403 or 407, which mean that the server did not process it, and a copy
of the request, such as one with a signed URL, counts as the request. An OAuth
client and tool search are non-goals (ADR 0002, "Non-goals"). The client's
errors (`MCPError` and its subclasses) are `MeshloopError`s, defined in `meshloop.errors` and
imported from `meshloop.mcp`. [ADR 0002](adr/0002-mcp-client.md) has the options, the trade-offs and
the limits.

## Usage and cost

ADR 0001 (`adr/0001-usage-and-cost.md`) fixes what the numbers mean. `input_tokens` counts every
prompt token, as the OpenTelemetry GenAI conventions define it. `cache_read_tokens` and
`cache_write_tokens` are the parts of it the provider read from, or wrote to, its prompt cache, so
`read + write <= input` always holds. Each provider's dialect is converted once, when the response is
parsed. Proof: "cache read and write tokens survive the server, the log and a replay exactly".

A reply with no usage block, or whose prompt or completion count is missing or is not a count (a
whole number of 0 or more, also given as a string of digits or a whole float), has unknown usage (`None`), never zeros, so its cost is unknown too. OpenAICompatible reads a
cache count that is not a count as 0. Counts that add up only when read the other way (a gateway
forwarding Anthropic's exclusive numbers under OpenAI's names) are added up. A `total_tokens` larger
than prompt plus completion (Gemini counts its thinking tokens only there) adds the difference to
`output_tokens`. With OpenRouter's BYOK (`is_byok: true`), the cost is OpenRouter's fee plus
`cost_details.upstream_inference_cost`, and unknown when that is missing. A token count above
10**15, beyond any real call, is taken as unknown usage where it enters the agent, so it can neither
overflow a cost nor make the log unreadable. AnthropicProvider already reads such a count so.
Likewise, a failed call's status that is not a three-digit HTTP status is recorded as null, so a
custom provider cannot make the log unreadable. `ModelFailed.status` and `ProviderError.status` are
the HTTP status of the failed attempt, when it had one.

A call's cost is what the provider reported, or else priced from its tokens with `Price(input,
output, cache_read=None, cache_write=None, tiers=None)`, in USD per million tokens. A read with no
read price is billed as fresh input, which can only overcount. A write with no write price makes the
cost unknown (`None`), because a write can cost more than fresh input and any default could
undercount. A reported cost that is negative, infinite or NaN is unknown too. A run's cost is
unknown as soon as one call's is, and with `budget_usd` set an unknown cost stops the run with
`error`, except that a final answer is kept.

A tool can say what it spent (C-9, HL-1): `ToolResult(output, cost_usd=...)` as its return value, or
`ctx.report_cost(usd)` as it spends. The second counts even when the call then fails, times out or
is cut off. It is written to the log at once (`tool_spent`), while the call runs: in a sync tool,
`report_cost` returns when the log holds the amount, and in async code `await ctx.report_cost(usd)`
does. (Without the `await` it is written a moment later, and what comes within 50 ms is one record.)
So a process that is killed later in the call loses none of it. Proof: "what a tool reports while it
runs is in the run's log at once, and counted once, so a process killed later in that call loses
none of it". The price is one write per report: report what a request cost, not each token. A log
that takes more than 5 seconds does not hold the tool up; the amount then waits as below. The cost
of a `ToolResult` comes when the call is over, and is stored with its result, or before it when a
check of the tool or an `on_tool_result` hook still has to read that. The fold adds each to
`cost_usd`, so the budget counts it, and `ctx.budget_left_usd` shows the next call what is left. A
hook may report on the context it gets, too.

Python cannot stop a thread, so a sync tool that timed out may go on spending while the model has its
result. Each run hears of every amount, whichever thread reports it (`_costs.py`), and `arun` writes
what no result holds before it decides on the next step, with the turn of the call that spent it. It
writes what there is at that moment, and leaves what comes in meanwhile for the next step, so a tool
that never stops reporting holds up neither the run nor a cancel. An amount that comes while no
`arun` drives the run waits, in this process, for the next one.

An amount is forgotten only once the log holds it. If the write that should store it fails or is
cancelled, `arun` names the amount in a WARNING as it leaves, and the next `arun` in this process
writes it. A write that failed may have landed all the same, so that `arun` first looks for the very
record in the log: no amount is lost, and none is counted twice. (A journal that does not give a
record back as it was stored, its time included, can have one counted twice, never lost.) A child
run's total that is lower than what the log says by now is older, and is not written.

A raise that opens an ended run again is read in the same way: when its write failed and had landed, or
another process wrote it, the next `arun` reads in the log that the run is open, and what its calls
report counts. Proof: "an open run counts each cost that its tools and agents report in this
process, and once, also when a write of its log failed, in the log or not, and when another process
wrote the raise that opened it again".

These are not counted:

- What comes in after the run has ended, whose log takes nothing more. A WARNING gives the amount.
- What a call had not reported when its process was killed, and the cost of a `ToolResult` it had not
  returned. With `max_cost_usd`, the call counts for its most instead
  ([Budget reservations](#budget-reservations-and-crashes)).
- What is not in the log when the process ends, or when another process goes on with the run. If an
  `arun` left it behind, the WARNING has named it. If a thread reported it after that, nothing has.
- What is reported on a copy of a context (`copy`, `pickle`), which is tied to no run. A WARNING says
  so. `dataclasses.replace(ctx, ...)` makes no such copy: it is the same call, and its costs count.
  In a process made by `os.fork()` every context is a copy.

One use can count an amount in the wrong place: copies of one log, in several journals, that go on at
the same time in one process. They are one run to this list, so one copy may count what a call of
the other spent, or refuse it with a WARNING. Replay such copies one after another.

An amount can be unknown. `None`, or a value that is no amount of money, makes the run's
cost unknown and never fails the call: the money is spent, and an error would have the model ask for
it again. The traces show it on the call's span; the backends' cost keys are on model calls only
(ADR 0004).

A spend that reaches the budget exactly stops the run (the check is `>=`). Proof: "a run that
spends exactly its budget stops at it, before the tools its last reply asked for".

Some models charge more for a longer prompt. Claude Haiku 5.5 costs $0.10 / $0.50 per million
tokens (input / output) for a prompt of 100,000 tokens or fewer, and $0.50 / $2.50 above (the Claude
API reference, read 2026-12-27). `Price(tiers=(PriceTier(above_input_tokens=100_000, ...),))` says so
(C-5). The size of the whole prompt, cached tokens included, picks the rates of the whole call, its
reply too; the call's cost and its reservation use the same steps. A price without tiers works as
before. Proof: "a price with steps by prompt size charges and reserves each call at the rate of its
own prompt, so the budget holds past a step".

meshloop never fills in a price that nobody gave (default taken 2026-12-27, owner to confirm). A tier
with no `cache_write` makes the cost of a cache write above the step unknown, whatever the rate below
it. A price that leaves out a step the agent knows of (the one above), or gives any rate above it too
low, a cache rate included, is still used as given, so calls past the step are priced low. The agent
says so when it is made with a `budget_usd`, before any money is spent, unless `max_context_tokens`
keeps prompts under the step, and once more when a reply passes it. The first check looks at the
prices of the models its calls may reach, the server-side fallbacks included, and not at others in a
shared `prices=`.

A model that a provider names is priced by its own name in `prices=`, or else as the model it is a
snapshot of: a date (`claude-haiku-5-5-20261101`, `gpt-5-2025-08-07`, `@20261101`) and then
Bedrock's `-v1:0`, under a router's `openai/` or Bedrock's `anthropic.` or `us.anthropic.` prefix.
The rule is the same for a whole reply and for one model's part of it (COST-N1). A version number is
not a date: `claude-opus-4-5` is not `claude-opus-4`. When two such names have different prices, the
price is unknown, and so is the cost of what that model answered, whatever the sent model's price.
The check that an eval's budget can be measured finds a price the same way. A reply whose model is
not the one sent (a router, a gateway's fallback) and has no price is priced at the sent model's
price, and the agent warns once per pair of models (L-K2a).

When several models served one call (server-side fallbacks), `model_responded.cost_by_model` keeps
what each one used and cost, and `result.cost_by_model` adds them up over the run's replies, summaries
included (C-11, COST-N5). What tools spent and lost attempts are in no model's part.
An attempt whose reply was lost, in a call that was answered in the end too, is in `cost_usd` and in
no model's part: nobody knows who served it. When the provider reports one cost for the whole call,
the parts have tokens and no cost.

AnthropicProvider caches with one lifetime for every breakpoint (`cache="5m"` by default, or `"1h"`;
`"off"` sends none), so `Price.cache_write` is that lifetime's write price. For Claude Opus 5.5 ($4
input, $20 output, $0.20 cache read, per million tokens), it is $5 per million tokens for "5m" and
$8 for "1h". The Agent warns, when it is made, if a model's `cache_write` fits the other lifetime's
rate (1.25x input for "5m", 2x for "1h").

`result.cache_hit_rate` is the share of the run's prompt tokens read from the cache. The agent, not
the provider, checks that the cache works (C-1), so the check is the same for every provider: it
logs one warning per model when calls that repeat the whole call before them read nothing back,
though that prompt was long enough to be cached. A provider that writes the cache entries itself
(`cache_ttl`) is told at the first such call. A server that caches on its own may miss now and then,
so there it takes three in a row. A call that several models served proves nothing, since each has a
cache of its own; one that a single model ran in parts counts with its longest prompt, not with
their sum. The shortest prompt a cache keeps comes from the provider (`cache_minimum(model)`), or is
taken as 4,096 tokens (thresholds: default taken 2026-12-27, owner to confirm). A provider with
`cache_ttl = None` caches nothing and is never warned about. Proof: "calls that repeat a prompt long
enough to cache and read none of it back log one warning per model, with any provider, and none when
nothing could have been read".

Three things are left out on purpose: a budget across runs, a built-in price table and a semantic
cache. [ADR 0001](adr/0001-usage-and-cost.md#non-goals) says why, and what to do instead.

Anthropic reports tokens and no price (`reports_cost = False`), so a
budget with this provider needs `prices=`.

Whether a provider reports each reply's cost decides what a budget needs (`reports_cost`). The
presets say so for their servers: openai, groq, vllm and ollama report none, so `budget_usd` without
a price for the model is a `ConfigError` when the Agent is made, naming the model. openrouter reports
costs, so a budget needs no price there; the agent only warns that a lost call cannot be bounded
without one. inferroute reports each reply's cost too (`cost_usd`, null when it cannot price the
call) and names the model it routed to (`x_routing.model`), so a budget needs no price there either.
A server whose reporting is not known (`reports_cost=None`) gets one more warning: unless it reports
each reply's cost, the run stops after its first reply. A preset moved with `MESHLOOP_<P>_BASE_URL`
keeps its preset's value. For a gateway in front of such a server that adds the costs, pass
`provider_options={"reports_cost": True}`, which wins over the preset. `base_url=` makes a plain
OpenAI-compatible provider, whose `reports_cost` is unknown unless passed.

## Journals

`MemoryJournal` keeps logs in a dict, and is safe to share between threads. `JsonlJournal` keeps
one JSON-lines file per run, `<prefix>-<hash>.jsonl`. The hash is the first 16 hex digits of the
SHA-256 of the exact run id, so two ids never share a file: not on disks that ignore case (macOS,
Windows), and not when one id spells another id's file name. The prefix only helps a person find a
run. Proof: "two run ids never share a log file".

- A prefix whose part before its first dot is a name Windows keeps for a device (`con`, `nul`,
  `com1`...) starts with `_`, because Windows would open `nul.txt-<hash>.jsonl` as the null device.
- The directory is made absolute when the journal is created, so a tool that changes the working
  directory cannot move a run's log.
- The journal uses a file at its paths only if it is a regular file, opened without following a
  link. It writes one only if the file has no other name and, on POSIX, belongs to the user. Its
  files are 0600, and the directories it creates are 0700.

`SqliteJournal` keeps every run of one machine in one SQLite file, with leases that expire and an
epoch that fences out a stale writer. `PostgresJournal` (`journal_postgres.py`, the `postgres`
extra) keeps the runs of many machines and many tenants in one Postgres database, with the same
leases, epochs and `FencedError`, on the database's clock; each record is kept as its exact text,
the key is `(tenant, run_id, seq)`, and row-level security with a key per tenant keeps one
tenant's runs from another's. Writes and syncs, Reading and Writers describe `JsonlJournal`; the end
of [The lease](#the-lease) describes `SqliteJournal`, and
[ADR 0008](adr/0008-postgres-journal.md) describes `PostgresJournal`; Schema policy holds for every
journal.

### Writes and syncs

Every append is `fsync`-ed before it returns. A new file also gets its directory `fsync`-ed, because
without that the file can vanish in a power cut even though its data was synced. So does each
directory the journal creates, in its parent. A directory sync that fails fails the append, with
two exceptions, as in SQLite: a directory that cannot be opened is not synced (Windows cannot open
one), and a sync that fails because the file system cannot sync a directory at all is ignored.

On macOS the journal uses `F_FULLFSYNC` by default, because a plain `fsync` there leaves the data in
the drive's own cache, which a power cut empties. It costs a few milliseconds per append, the
trade-off SQLite makes with `PRAGMA fullfsync`. `full_fsync=False` turns it off, and a file system
that cannot do it gets a plain `fsync`.

A task cancelled (`task.cancel()`) in the middle of an append waits for that write to finish, however
slow the disk: the record may land, and the run's state must not fall behind the log. So cancel
latency is at least one stalled `fsync`, and an event stored during the cancel still reaches
`on_event`.

### Reading, torn lines and checksums

`load` only reads. A crash in the middle of an append can leave the last line cut off: no newline
yet, or zeros where the data never reached the disk, so that the line is not JSON. That write was
never acknowledged, so nothing acted on it, and `load` leaves it out. The next writer copies the
cut-off bytes to `<file>.torn` as evidence and cuts them from the log, so the next line starts
clean.

Each line ends with a CRC-32 of its bytes, as a last `"crc"` key that the journal checks and takes
off before the record is parsed. So a flipped bit is a `LogError`, never a quietly different event.
Logs written before checksums (golden-v1) load as before, but once a log's first line has a
checksum, every line must. A last line that is whole JSON but cannot be read (a 5,000-digit number)
is refused too, never left out. A bad line anywhere else is real corruption and raises `LogError`.
Proof: "a flipped bit in a JSONL log is a LogError, never a different event".

`SqliteJournal` makes the same promise in its own way: a checksum per row, over everything the row
says and its place (its run and its seq), so a row that a damaged index hands to another run does
not match either. Rows written before layout 2 have none and read as before; once a run has a row
with a checksum, every later row of it must. What no checksum can catch is a record that is not
there at all: damage in SQLite's index can hide a run's last records, even all of them, and what is
left reads as an earlier state of the run. Proof: "a flipped bit in a JSONL or SQLite log gives the
log as it was, a clean prefix or a LogError, never a changed log". `PostgresJournal` has no
checksum of its own: the server's data checksums do that job (ADR 0008).

Anything that reads JSONL log files directly (OpenTelemetry, evals, a SQLite import, a script) must
read them through `JsonlJournal.load`: `meshloop.events.load_record` alone refuses the `"crc"` key
as an extra field.

### Writers

The writer remembers the file's exact size and checks it before each append. On POSIX, a writer
without the lease also locks the log while it writes (the lease keeps it locked), so a second writer
is refused with `LogError` and nothing is written. On Windows, where the log itself cannot be locked,
it holds the run's lock file while it writes, to the same effect. A failed write or `fsync` is taken back and raises
`StorageError`, so retrying the same append is safe, and the take-back never cuts a line that another
writer added after it.

A failed `fsync` is never retried, because after one the cached pages cannot be trusted (PostgreSQL's
"fsyncgate", 2018). Nothing in the process vouches for those bytes again either: a file whose sync
failed while bytes of it stayed in place takes no more appends in this process, and a new process
reads the file again. A lease holder keeps what its `load` parsed, so a resume reads the file once.

File work runs on the journal's own threads (`meshloop-journal`), never on asyncio's default
executor, where hung sync tools could hold up an `fsync`. When no thread can be started, journal
work (including a lease's take and let-go) runs in the caller. A copy the pool queued may run later,
and it acts only on its own lease. The child of a `fork()` starts with new journal threads and none
of its parent's leases.

### The lease

The lease is a lock on `<file>.lock` (`flock` on POSIX, `msvcrt.locking` on Windows), so it also
stops other processes and other journal objects on the same folder. On POSIX the lease also locks
the log itself once the log exists (for a log this process may only read, see below). After locking
`<file>.lock`, it checks that the name still points at the file it locked, so a lock file that
someone deletes or replaces lets no second driver in.

The operating system drops the locks when the process ends, even after `kill -9`, so a crash never
leaves a run locked. A child of `fork()` closes, never unlocks, every file its parent had locked or
was locking at that moment, so a worker that a tool forked neither frees the lease nor keeps it after
its parent dies.

- That covers the lease's lock file and pin, and a log being written without the lease (which that
  writer also unlocks before closing, so even a writer killed in the middle of a write leaves no
  lock to a worker it forked).
- It also covers a file still being opened, since a fork waits until the journal has noted it. That
  wait is for the open alone: the journal takes no other lock while it holds the fork lock, so a
  fork from a signal handler while the main thread holds a journal lock cannot hang.
- An append made while a lease is being let go is an append without the lease.
- A fork from C code that runs no Python fork handler is out of reach.

Other file systems:

- Linux NFS works: the pin opens the log for writing where it may. A log the process may only read
  is pinned for reading where the file system allows that. On Linux NFS, where an exclusive lock
  needs the file open for writing (EBADF), such a log is not pinned, and the lock file alone holds
  the lease; this process cannot write that log anyway. EBADF from a log open for writing is a
  storage failure, and the lease raises `StorageError`.
- A file system that cannot lock at all leaves unleased writers the size check alone, and `lease`
  raises `StorageError`.
- Known limit: on Linux CIFS (5.5 and later) flock locks are mandatory, and the pin's lock would
  block the journal's own reads and writes, so a leased run cannot be driven from a CIFS mount
  (Azure Files over SMB, for example). The architect is deciding the design.

A local lock never expires: a process that is paused (a long GC pause, `SIGSTOP`) keeps its runs,
and nothing races. This is by design for `JsonlJournal`, not an oversight: an OS lock has no clock,
so a frozen process keeps its lease until it wakes or dies (runtime gap G16). Where a stuck worker
must not hold its runs, use a journal whose leases expire and fence: `SqliteJournal` on one machine
(below), or `PostgresJournal` across machines (ADR 0008).

A lock that never expires has a cost: a worker that is stopped but not dead (`SIGSTOP`, a debugger,
a hung tool) keeps its runs until a person kills it. `SqliteJournal` (`journal_sqlite.py`) keeps
every run of one machine in one SQLite file (WAL, `synchronous=FULL`, every append one
`BEGIN IMMEDIATE` transaction, and on macOS `F_FULLFSYNC` by default, as `JsonlJournal`) with leases
that expire. A lease gets the run's next **epoch**, is renewed in the background and released when
the block ends; epochs never repeat. Every append checks, inside its own write transaction, that its
journal still holds the run at its epoch (or, for an append made without a lease, that nobody else
holds the run), and otherwise raises `FencedError` (a `LogError`, never a `StorageError`: a retry
fails the same way) and writes nothing, even a record identical to the stored one. So a worker that
wakes up after another took its run cannot send an email twice, nor drive the run past its new
holder by reaching a seq first, which the agent's random attempt ids alone would not stop. The epoch
is a fencing token, as described in Martin Kleppmann's "How to do distributed locking" (2016). For a
lease holder, the clock decides only when its run may be taken over, never whether its write lands.
The journal keeps the rules of `JsonlJournal`: every row is parsed with `load_record`, a failure of
the storage is `StorageError` with the `sqlite3` or OS error as its cause, and it writes only
regular files with one name that belong to its user, made 0600. The file must be on a local disk,
and only SQLite may open it: on POSIX, a process that opens and closes the database file itself
(`Path.read_bytes`, `shutil.copy`) drops its SQLite locks on it, so copy it with SQLite's backup
API. Since layout 2 each row carries a CRC-32 of its run id, seq, version, time and event text
([Reading](#reading-torn-lines-and-checksums)).
Whoever makes the journal closes it (`close()`, `await aclose()` or `async with`); the agent does
not. Proof: "a worker paused past its lease is fenced out: none of its writes land, so it never
repeats a side effect that the run's new driver already ran". Options, measurements and limits:
[ADR 0003](adr/0003-sqlite-journal.md).

### Catching up, and a journal of your own

`on_event` shows an event at most once, so a consumer that was down has gaps.
`meshloop.journal.read_after(journal, run_id, after_seq)` returns the records past the last seq it
handled, in order, and refuses a log with a hole rather than hand out one. It uses the journal's
optional `load_after(run_id, after_seq)`, which `SqliteJournal` and `PostgresJournal` have, and a
whole `load` otherwise.

A product may keep its logs in its own store, with a class that has `load` and `append` (and best a
`lease`). `meshloop.journal.check_append(existing, record, run_id)` is the write rule as a function,
and `meshloop.journal_kit` has every rule of this chapter as a check that needs no test framework:
`await check_journal(lambda: MyJournal(...))` runs them all and names each one that the journal
breaks. Every journal of meshloop runs the same checks in its tests, and each check is tried on a
journal that breaks its rule. The kit cannot see whether a record survives a crash: kill a process
for that, as `tests/chaos` does. The optional methods (`lease`, `load_after`, `unfinished`) are found
by name, so a journal that wraps another must pass them on.

### Deleting old runs

meshloop deletes no log, and has no function that does: how long to keep one is your rule (a law, a
disk, a customer who asks), and on Postgres the application's role may not delete at all, by design.
So here is what is safe, and a recipe for each journal; a test runs each of them as it is written
here (default taken 2026-12-27, owner to confirm).

- **Only a run that has ended.** An open log is the only record of what the run already did. To get
  rid of an open run, end it first: continue it with `arun(run_id=..., cancel=event)`, with the
  event set.
- **Not while a caller may still use its id.** The log is what makes a run id work once: the same id
  after its log was deleted is a new run, with new idempotency keys, and it does every side effect
  again. Keep a log longer than any queue, webhook or user can send its id again.
- **Not while its parent is open.** A tool that runs another agent reads the child's answer from the
  child's log. A child ends after its parent began, so the recipes keep every run that ended after
  the oldest open run began. One run that nobody ends therefore keeps them all: `set_aside`, and
  `unfinished(paused=True)`, show it.
- Keep the lease rows, and the empty `.lock` files. They hold no text of a run, and a lease row holds
  the number that shuts out a worker that wakes up late.

The recipes delete what ended more than 90 days ago. To archive first, copy: `VACUUM INTO
'runs-2026.db'` in SQLite makes a journal that `SqliteJournal` opens, a JSON lines log can be moved to
another folder, which is a journal too, and Postgres has `pg_dump`.

SQLite, with the `sqlite3` tool, also while workers run:

```sql
-- retention: sqlite
DELETE FROM records WHERE run_id IN (
    SELECT run_id FROM records
    WHERE substr(event_json, 1, 22) = '{"type":"run_finished"'
      AND at < unixepoch() - 90 * 86400
      AND at < (
          SELECT coalesce(min(coalesce(at, 0)), 1e18) FROM records
          WHERE seq = 0 AND run_id NOT IN (
              SELECT run_id FROM records WHERE substr(event_json, 1, 22) = '{"type":"run_finished"'
          )
      )
);
```

The text stays in the file's free pages until SQLite uses them again. When it must be gone, run
`VACUUM` and then `PRAGMA wal_checkpoint(TRUNCATE)` while no worker runs.

JSON lines, from Python (a log that cannot be read stops it, before anything is deleted):

```python
# retention: jsonl
async def delete_old_runs(journal: JsonlJournal, older_than_s: float = 90 * 86400) -> None:
    waiting = await journal.unfinished(paused=True)
    began = [(await journal.load(run_id))[0].at or 0 for run_id in waiting]
    before = min([time.time() - older_than_s, *began])
    keep = {journal.path(run_id) for run_id in waiting}
    for log in journal.directory.glob("*.jsonl"):
        if log not in keep and log.stat().st_mtime < before:  # nothing writes to an ended run
            Path(f"{log}.torn").unlink(missing_ok=True)
            log.unlink()
```

Postgres, as a role made for this: it needs `USAGE` on the schema, `SELECT` and `DELETE` on
`records`, and `BYPASSRLS`, since the policies let no role delete. Never give it to the application.

```sql
-- retention: postgres
WITH ended AS (
    SELECT tenant, run_id, written_at FROM meshloop.records
    WHERE record ~ '^\{"v":[0-9]+,"seq":[0-9]+,"at":[^,]+,"event":\{"type":"run_finished"'
), oldest_open AS (
    SELECT coalesce(min(written_at), 'infinity') AS began FROM meshloop.records r
    WHERE seq = 0 AND NOT EXISTS (
        SELECT FROM ended e WHERE e.tenant = r.tenant AND e.run_id = r.run_id
    )
)
DELETE FROM meshloop.records r USING ended e, oldest_open o
WHERE r.tenant = e.tenant AND r.run_id = e.run_id
  AND e.written_at < now() - interval '90 days' AND e.written_at < o.began;
```

### Schema policy

Records are read strictly: a field this version does not know, or any `v` other than the current
one, raises `LogError`. A reader never guesses. So any change to what is stored bumps `v`, even one
new optional field, and a newer meshloop keeps reading every older version by converting it as it
reads.

`tests/sdk/data/golden-v1.jsonl` and the thirty-nine `golden-v1-shapes-*.jsonl` logs are version 1 logs
that are never edited. Together they hold the other value of every optional and enum field, in one
log per way a run ends.

- `golden-v1-shapes-refused` and `golden-v1-shapes-provider-unavailable` end with the stop reasons
  ADR 0007 added; the second is a run left open.
- `golden-v1-shapes-refusal` and `golden-v1-shapes-content-filter` are older shapes: they end with
  `error`, as such runs did before `refused` existed.
- `golden-v1-shapes-defaults-answer` and `golden-v1-shapes-defaults-cancelled` leave out every key
  that has a default; a test reads those keys from the record schema and requires some golden line
  to leave out each one.

- `golden-v1-shapes-tool-choice-reset`, `-context-full`, `-context-window` and `-tool-output-stored`
  hold the shapes of ADR 0009 (`tests/sdk/data/golden_loop_shapes.py` wrote them).
- `golden-v1-shapes-paused-and-decided`, `-stop-requested`, `-tool-stopped-the-run`,
  `-rejected-answer`, `-max-tool-calls`, `-limits-raised` and `-defaults-limits-raised` hold the
  caller's controls (`tests/sdk/data/golden_controls.py` wrote them).
- `golden-v1-shapes-compaction`, `-defaults-compaction` and `-too-long` hold those of ADR 0011
  (`tests/sdk/data/golden_compaction.py` wrote them), and `-held-back` that of a side effect that is
  not done again after a summary (`tests/sdk/data/golden_held_back.py`).
- `golden-v1-shapes-tool-costs` and `-child-run` hold those of a tool's cost, an agent run as a tool
  and outside text in the input (`tests/sdk/data/golden_agent_shapes.py` wrote them).
- `golden-v1-shapes-agents-share`, `-child-share`, `-share-held` and `-share-raised` hold those of
  agents that share a budget side by side (`tests/sdk/data/golden_money_shapes.py` wrote them).

A change that stops one of them loading, or folding, is a breaking change of the log format. Proof:
"every version 1 golden log still loads and folds". A stop reason or a defaulted field added later
gets a new golden log of its own; an existing one is never edited.

Loading is not enough for a run that waits for a person: the products pin meshloop at f4814ea, and
their stores hold runs that version paused. `golden-f4814ea-needs-approval` and
`golden-f4814ea-outcome-unknown` were written by f4814ea itself (`tests/sdk/data/golden_f4814ea.py`)
and are never edited either; `test_upgrade.py` answers each pause with today's SDK and checks that
the run finishes without asking the model again for what the log holds and without running the
cut-off side effect again (X4). Proof: "a run that meshloop f4814ea paused, today's meshloop
continues to its end". A change that fails it strands paused runs when a product moves its pin,
so it needs a migration. The evals read every golden log too: a test feeds each one to every
reader in `meshloop.evals`, and between them the golden logs end in every stop reason and hold
every event type, so a new one cannot be silently misread (E13). Next to them,
`record-schema-v1.json` is a snapshot of the record's JSON schema, and a test compares against it,
so any change to what a record can hold is seen and decided on (`MESHLOOP_WRITE_SCHEMA_SNAPSHOT=1`
writes a new one to review). A journal stores only what it can read back: a record of another
version, or one whose line its own reader would refuse, is a `LogError`, and nothing is written.
Checksums belong to how a journal stores a record, not to the record, so each journal keeps its own
integrity checks.

The tables of `SqliteJournal` and `PostgresJournal` have a layout version of their own, apart from
the record's `v`. A change of a layout is a forward migration, in one transaction, and it comes with
a test that starts from a file (or schema) the version before it wrote: for SQLite,
`tests/sdk/data/golden-sqlite-layout-<n>.sql`, which a test requires for every layout before the
newest. There is no way back: an older meshloop refuses a file of a newer layout and says so, so
stop the old workers of a file before the first new one writes to it (default taken 2026-12-26,
owner to confirm; ADR 0003).

Version 1 has not been released, so fields and events were added to it in place: `nonce`, `system`,
`reported` and `outcome_requested`, and then ADR 0007's `model_requested`, `model_failed` and
`cancel_requested` events and its `run_started.limits`, `model_responded.lost_attempts`,
`tool_started.attempt_id` and `outcome_requested.note` fields, with `model_responded.usage` allowed
to be null, and ADR 0009's `tool_output_stored` event, `context_full` stop reason and
`run_started.reset_tool_choice` and `limits.max_context_tokens` fields, ADR 0011's
`compaction_requested`, `context_compacted` and `compaction_failed` events and `model_failed.too_long`
field, and then the caller's controls:
the `run_paused`, `stop_requested`, `answer_rejected` and `limits_raised` events, the `max_tool_calls`
stop reason, and the `approval_decided.note`, `retry` and `by`, `tool_finished.stop` and
`limits.max_tool_calls` fields. Then came the `tool_spent`
and `children_waiting` events, `run_started.parent_run_id`, `parent_call_id` and `outside`,
`tool_finished.partly_done`, and `cost_usd` and `child_run_id` on `tool_finished` and
`tool_output_stored`, and `run_started.outside_tools` (the definitions of MCP tools). Last came
`tool_finished.repeats` and `compaction_failed.request_hash`, the `tool_reserved` event,
`tool_started.reserved_usd`, `run_started.share_usd`, `by_parent` and `share_usd` on
`limits_raised`, and `holds_usd` in `children_waiting`. Those seven fields are stored only when they
say something, so other records keep their bytes. The `run_resumed` event came after that.
`record-schema-v1.json` shows them all. After the first release, the same change needs
version 2.

The set of logs the fold accepts can also grow with no change to a record's shape, and an older
meshloop then refuses a log a newer one wrote. HN1 did that: a copy of an idempotent call may now
start under the first copy's key, which meshloop before HN1 refuses with a `LogError`, even in
`aget`. N7 did it again: a copy may be written differently from the first one. ADR 0009's event, stop
reason and fields do it too, and so do ADR 0011's events, in the runs that compact, and the caller's controls, above all a log that goes on after a
`run_finished`. Before the first release a note is enough: do not roll back to an older meshloop over runs
that are still open (default taken 2026-12-26, owner to confirm). After it, such a change bumps `v`
like any other.

## Providers

### OpenAI-compatible

`OpenAICompatible` speaks the Chat Completions API over `httpx`. One shape covers OpenAI, Groq,
OpenRouter, vLLM, Ollama and InferRoute. It keeps one pooled client per event loop (keep-alive instead
of a TCP and TLS handshake per turn, with an idle connection kept for 30 s, longer than a turn's
tools usually run; a client works only on the loop it was made on). It uses separate connect and
read timeouts, and a deadline per attempt, `request_timeout_s`. The read timeout is the longest
wait for the next bytes of a reply: 600 s, as the official SDKs give reasoning models. The
deadline (600 s too) bounds a whole attempt of `complete()`, so a server that trickles bytes cannot
hold that call. A stream is bound by the deadline only until its first piece reaches the caller.
After that, a long reply is still being written, so a stall cuts it and its length does not:
the read timeout also bounds each wait for the stream's next event, and keep-alive comments do not
count as one, so a server that shows a piece and then sends only comments cannot hold the run
(HN10). Only the waits on the server use up that limit: the time the caller spends with a piece
(a slow async `on_delta`) is not the server stalling, so it never counts (default taken
2026-12-26, owner to confirm). `max_response_bytes` bounds its size. `stream_timeout_s`, for the
whole stream from its request to its last byte, caller's time included, is off by default, as in the
official SDKs, so a long healthy reply (tens of thousands of tokens from a reasoning model) is never
cut; a caller that wants a hard limit sets it (default taken 2026-12-26, owner to confirm). A stream
cut by either is charged and not retried, since its start was already shown.

It retries only what can succeed on a retry (ADR 0007 A): timeouts, dropped connections, 408,
409, 429, every 5xx except 501 and 505 (500, 502, 503, 504, Cloudflare's 520-524 and 529 among
them), and a 200 whose error object names one of those. It never retries 501, 505 or another 4xx.
A server's `x-should-retry` header overrides this rule. Waits use exponential backoff with full
jitter. `retry-after-ms` or `Retry-After` overrides the computed wait; one longer than
`max_retry_after_s` (60 s) ends the call at once, as retryable, since trying sooner would only fail
again (default taken 2026-12-26, owner to confirm), and `max_retry_time_s` can bound the retries in time. A retry has no side effects, but an
attempt that reached the server and got no usable reply may have been billed: such attempts are
reported as `lost_attempts`, and the agent charges them against the budget.

The billing contract with InferRoute (its package 6 builds the other side): on every error reply
InferRoute sends `X-InferRoute-Billed` with `no` (no provider was charged), `maybe` (a timeout or a
cut after the request was sent) or `yes` (charged, and the reply was lost); the status stays as it
is, so an older client keeps working, and the body's code says the same (for example
`upstream_timeout_maybe_billed`). With `maybe` or `yes`, `OpenAICompatible` never sends the call
again itself, whatever the status or `x-should-retry` say, and a 200 that fails (an error object in
its body, a stream cut off) counts as an error reply here: the `ProviderError` says the call may have
been billed and counts the attempt as lost. It is marked retryable, so the attempt is charged at its
reservation and the run stops open, with `provider_unavailable`: whether to pay for another try is
the caller's decision, and `arun(run_id=...)` makes it, continuing from the log (N2; default taken
2026-12-26, owner to confirm). `MODEL_ATTEMPTS` still bounds how often one turn can be tried. A
value outside the three counts as `maybe`. With `no`, the status's retry rule holds, and the
attempt is not counted as lost. A reply without the header (any other gateway) keeps the rule
above.

Every failed call is a `ProviderError`. That includes a reply that cannot be read (not JSON, no
choices, a message that is not an object, a body that does not unpack or that is compressed twice
over or in a coding the provider did not ask for, a reply larger than `max_response_bytes`), a 200
whose choice failed part way (finish_reason "error", OpenRouter's documented mid-generation
failure), and a request that cannot be encoded (a tool schema with NaN). So the run records
`model_failed` instead of crashing. A failure that may pass (`retryable`: an outage, a rate limit)
leaves the run open with `stop_reason="provider_unavailable"`, and a later `arun` calls the model
again (at most 5 requests per turn). Any other failure ends the run with `error`.

No error message contains a secret. Proof: "no error message of OpenAICompatible holds its API
key".

- That covers the API key, a key sent in `headers=` (Azure's api-key, x-api-key, a ready-made
  Authorization), and the credentials and key-like query values of `base_url` (credentials there
  are sent as HTTP Basic auth, and repr shows query values as `***`).
- Messages quote server replies and httpx errors, either of which can echo a secret, also
  JSON-escaped or percent-encoded. So each message is redacted where the failure is made, and no
  frame of its traceback holds the raw text.
- A header or query value shorter than 8 characters is never redacted, while URL credentials are
  redacted at any length.
- A `base_url` or proxy URL in a `ConfigError` shows everything before its last '@' as `***`, and
  each query value as `***`, found in the URL as given. So an unencoded '@' inside a query value
  hides that whole value, never leaving its tail. Stretches that overlap or lie one inside another
  are hidden as one, so no piece shows between two masks. An example is a password that holds
  '?w=x&', which reads as a query value inside it.
- When the URL may hold credentials, httpx's own parse error is replaced by a hint to
  percent-encode them.

A setting that can never work is a `ConfigError` when the provider is made: a key with a space or a
line break inside it, a timeout of zero, TLS certificates that cannot be loaded, a proxy variable
httpx cannot use, an `extra_body` that is not plain JSON, a `base_url` with a fragment, two headers
that differ only in case, or an Authorization header next to `api_key=`. Whitespace around a key,
as when it is read from a file, is dropped.

The provider asks only for gzip and deflate, whatever httpx's own default, and unpacks a reply
itself, a piece at a time and never past `max_response_bytes`. That holds for a whole JSON reply to
a stream request too. So a compressed reply, a zip bomb included, is refused at the cap. While
refusing it, the provider takes about twice the cap in memory at most (zlib's buffer as it grows),
never what the bomb would unpack to. A reply under the cap takes a few times its size while it is
joined and parsed. A reply compressed twice over, or in another coding, is a `ProviderError`.
`headers=` cannot set Content-Type, Content-Length or Accept-Encoding.

An Agent closes only a provider it made from a model string. A provider passed with `provider=` is
left open by `aclose()`, `async with` and `run()`, because other agents may share it, even mid-call:
whoever made it closes it.

Streaming (see [Streaming](#streaming) for the agent's side): `stream()` releases the connection
before the final response is yielded. A body that holds events is an event stream from its first
event on, whatever its label (events labelled text/plain, say). A reply that holds no event and is
not labelled text/event-stream (a server that ignored `"stream": true`, a proxy's page) is read
whole, as `complete()` reads it, and shown as its pieces. A body labelled text/event-stream that
holds no event is a stream cut off: it is retried, and each attempt is charged. A stream with no
choice in it fails as `complete()` fails a reply without one.

Request settings (`tool_choice`, `parallel_tool_calls`, `response_format`, `reasoning_effort`,
`metadata`) are sent only when set, and a declined reply sets `message.refusal` and finish_reason
"refusal". Reasoning a server needs back (DeepSeek's `reasoning_content`, Gemini's per-call
`extra_content`) is kept as `provider_state` and sent back only to this dialect.

### Model strings and presets

A model string such as `"groq/llama-3.3-70b-versatile"` picks a preset: the server's URL, the
variable the key is read from, and the field for the output-token limit (OpenAI's reasoning models
refuse `max_tokens`, so the `openai` preset sends `max_completion_tokens`). With `base_url=`, no
preset applies and the model string is sent exactly as written.

- `provider_options=` passes options to the preset's provider (`{"read_timeout_s": 600}` for a slow
  reasoning model, or `{"reports_cost": True}`). The preset's URL and key variable still apply, and
  the model is sent without its prefix. An option wins over the preset's own setting
  (`max_tokens_param=`, `reports_cost=`). An option the provider does not take raises `TypeError`
  when the Agent is made.
- `"anthropic/<model>"` is not a preset: it makes an AnthropicProvider (below), and `base_url=`
  still means an OpenAI-compatible server.

### Anthropic

AnthropicProvider (`pip install 'meshloop[anthropic]'`) speaks Anthropic's Messages API through the
official anthropic SDK, and `import meshloop` never imports it. `"anthropic/<model>"` makes one.

Its key is `api_key=`, else `ANTHROPIC_API_KEY`. Else the SDK looks, in order, at
`ANTHROPIC_AUTH_TOKEN`, the profile `ANTHROPIC_PROFILE` names, workload identity federation and the
active profile from `ant auth login`. Finding none is a `ConfigError`. A `client=` option brings its
own key and address, so then neither variable is read. `MESHLOOP_ANTHROPIC_BASE_URL` moves it.
`base_url=` takes no user name, password, query or fragment (the HTTP library would send URL
credentials in place of the key); for a gateway that needs them, pass a `client=` set up for it.

Every call streams. The SDK's retries are off, and the provider retries by the same table (ADR 0007
A), except that a Retry-After longer than `max_retry_after_s` (60 s) ends the call as retryable. A
sign-in token the API refuses (HTTP 401) is replaced once, at once, without counting as a retry or a
lost attempt, so the call keeps all of its retries. A reply is complete at message_stop: a
connection that drops after it costs neither the reply nor a second paid attempt, and a body that
never ends after it is not waited for (the rest of the body is read for at most a second, or
`timeout_s` when that is shorter).

Content blocks, thinking included, are stored (`ProviderState`, dialect `anthropic-messages`) and
sent back unchanged, but for two things. Tool call ids are replaced by the ids the agent gave the
calls. And after a server-side fallback, the blocks the API says to leave out are left out: before
the last `fallback` block, only text, the `fallback` blocks and server tool calls that have their
results go back, so the declining model's thinking and tool calls do not.

AnthropicProvider also lets the message's own fields win when its stored blocks could not be sent
again, such as a lone surrogate the agent cleaned in the text, or a NaN. It sends
`thinking={"type": "adaptive"}` and never switches thinking off (`thinking=None` for Claude Haiku
4.5). `temperature`, and `reasoning_effort` of none or minimal, are a `ProviderError` before
sending. Tools carry `eager_input_streaming: true` (`eager_input_streaming=False` for a proxy that
refuses it). Arguments are the streamed text exactly, and the toolbox checks them.

Claude Opus 5.5, Sonnet 5.5, Fable 5.1/5.2 and Mythos 5.1/5.2 answer a forced `tool_choice`
("required" or a named tool) with HTTP 400. For these models AnthropicProvider sends `auto` instead
(keeping `disable_parallel_tool_use`), with one warning per model, so the run goes on rather than
failing at its first call; the model may then answer without a tool, so steer it from the prompt,
or use `response_format` (X2; default taken 2026-12-26, owner to confirm). Claude Opus 5.5's
default effort is medium: set `reasoning_effort` when depth matters.

`fallbacks` is off by default. For Claude Opus 5.5, Claude Fable 5.2 and Claude Sonnet 5.5, pass
`fallbacks="default"`. When the model declines (stop_reason "refusal"), the API runs a fallback
model chosen by the refusal's category (beta server-side-fallback-2026-07-01); a list such as
`["claude-opus-4-8"]` names the models instead. Give each fallback model its own price in
`prices=`: `usage_by_model` names every model that ran, and each part is priced at its own model's
price, so a model without a price makes the cost unknown. Without a fallback, a refusal ends the
reply as declined: content None, and `refusal` holds the API's explanation.

Messages quote server replies, httpx errors and the anthropic SDK's errors, any of which can echo a
credential: the key, a sign-in token that only the failed request carries, a password in an
address, or a query value of `ANTHROPIC_BASE_URL` or a `client=` address that may be one. Such a
query value has 8 characters or more, and either a name like auth, key, token, secret, pass, pwd,
cookie, session, sig or credential, or 20 characters or more.

- Every form of each is redacted. That is the form as written, and the forms a server may decode it
  to: a password with its percent escapes decoded, and a query value both with its percent escapes
  decoded and as a form, where a '+' is also a space. Each form is also redacted JSON-escaped and
  percent-encoded.
- A decoded form of a query value that has fewer than 8 characters, spaces aside, is not redacted,
  just as a value written that short is not: `%41%42%43` decodes to `ABC`, which is no key, and
  redacting it would blank out every word that holds it.
- Anything shaped like an Anthropic key or token is redacted too.
- No SDK exception is chained to the `ProviderError`, so a traceback cannot show them either.

These tests run only with the extra installed, so no proof row rests on them (see the last
section).

## Evals

ADR 0005 (`adr/0005-evals.md`) holds the reasons. `meshloop.evals` runs a `Suite` of `Case`s,
with a fresh agent per trial. Every run goes into the store's journal under an id made from the
suite, the case and the trial (`eval/<suite>/<case>/<trial>`, with `/restart-<n>` when a trial
starts over), and a judge's run goes under `<trial run id>/judge/<key>`. Next to the runs, each
trial has a record (`TrialRecord`), written before its first run, that says what the trial
measures: the case's key and the agent's key. So an eval that crashed, was cancelled or ran out
of budget resumes on the same store: finished trials are read back from their records, cut-off
runs continue from their logs, and nothing in the store is bought twice.

A store holds one version of a suite and one agent configuration. Before any model call, every
trial is checked against its record and its log: a changed case, or an agent with another
fingerprint or other settings, is a `ReplayError`. For this check the agent factory is called
with `setup.world` None, so no world is made; worlds are made only for trials that run, under
the concurrency limit. The agent's key places every `Agent` parameter in one of four lists, and
a test walks the signature, so a new parameter is placed on purpose: in the fingerprint; in the
key by value (limits, the agent's own budget, temperature, reasoning effort, prices, approvals,
each tool's timeout, output limit, `key_valid_s` and `max_cost_usd`), where a setting at its default adds nothing;
in the key
through its provider (each setting of a provider meshloop ships that changes the request:
Anthropic's thinking, cache and fallbacks, an OpenAI-compatible server's extra body fields); or
left out (how the request travels: the server's address, key, timeouts and retries; metadata;
the journal; code). An agent that runs other agents as tools (`Agent.as_tool`) also has the key of
each of them in its own, so a changed prompt two levels down needs a new store too.
Two more tests walk the signatures of the ways `meshloop.tools` makes a tool
(`Tool`, `FunctionTool`, `@tool`) and of each provider meshloop ships, so a tool or provider
setting is placed on purpose too. A test pins the key's format, which freezes before the first
paid suite. Changed graders grade the stored runs again, for free. With a world, a trial whose
run reached a tool cannot continue once its world is gone: it starts over with a fresh world,
unless every grader that reads the world (`Grader.reads_world`) already gave its verdict under
the same terms; then only the other graders grade the finished run again.

The suite's budget is the SDK's own count: the suite's journal folds each run's log with
`RunState` after each event, so reservations and lost attempts count as they do in the run's
`cost_usd`. An agent used as a tool has a log of its own, and its caller's log learns what it cost
only when the call ends or waits. A trial that was cut off before that (the budget, a timeout,
SIGKILL) looked nearly free, and every later invocation could spend the whole budget again. So the
harness finds the runs below a trial's run by their ids, which are the idempotency keys of the calls
in the caller's log (`evals/_family.py`), and counts each run once, from its own log. The id of a run
that a tool names itself (`arun(run_id=..., parent=ctx)`) is kept in the trial's record before that
run starts. The trial's cost, its tokens and its models cover them all. The reservation of a call in
flight is in the spend and in the report, but does not end the suite: it is what the call could cost
at most, and ending there would throw away calls beside it that are paid for. A call that was cut off
counts at its reservation from then on. A run stops between steps, and the suite overruns by
at most one model call per running agent (a trial has one, unless it runs others side by side); a
world trial that has acted on its world runs to its end instead. With a budget,
an agent or a judge whose cost could never be known (no price, and a provider that reports none)
is a `ConfigError` before any model call, and so is an agent below that has a journal of its own,
where the eval could not stop it. `timeout_s` counts a run's time across invocations, the time that
the agents below it used before a crash included.

An error (a trial that could not be judged) is kept in its record as a note, never reused, and
in no pass rate. So is an outage (`Outcome.OUTAGE`, X1): a run that stopped at its own budget
while its replies alone were under it, because attempts the provider lost (each charged at its
reservation) spent the rest; the trial starts over next time, and the report counts outages apart
from errors. A provider outage is such an error, never a failure: the run stays open
(`provider_unavailable`), and the next invocation continues it, unless the run had acted on a
world, which ends with the invocation. An attempt that says nothing about the agent (the SDK's
breaker gave up, the provider refused the call, an unknown side-effect outcome when the suite has a
world, an error after the world was lost, an outage after the run acted on its world) starts the
trial over, at most 3 times; its note shows the provider's status. A refusal, an empty reply and an
answer that does not fit the `output_type` are graded: they are the model's doing. Token counts a
provider did not send are never read as zero: `usage_known` says so, and the table marks the count
as partial. Reports are JSON plus a table, with each case's pass rate, pass@k and pass^k (the
unbiased estimators), and `Report.compare` is the CI gate: it fails on a drop larger than
`max_drop`, and whenever it cannot measure (another suite, unfinished trials, errors or outages in
either report, no case in common).

A pass rate moves by luck, so a drop fails the gate only when it is larger than `max_drop` and
luck does not explain it (ADR 0005, amendment N1). Two exact tests decide that: one of the mean
over all cases, and one of each case, since the mean hides a case that falls while another rises.
Each gets 2.5%, and the tests of the cases share theirs by Holm's method, so the two together
fail an unchanged agent in at most 5% of comparisons, however many cases there are. (Where no
case could be named, as at one trial each, the mean gets all 5%.) A case that falls from every
trial passing to none, with two trials or more, always fails. That rule is outside the 5%: an
unchanged case can do it at most 1 time in 4^trials, which matters at 2 or 3 trials and many
cases (40 cases of 3 trials that pass 80% of the time: 16% of runs), so use 5 trials or more
there. The table prints the bound with that rule in it, and the smallest drop the gate could
have caught, next to the verdict. A case that fell further than one unchanged case in ten does by
luck, and fails nothing, is named with the number of trials that would settle it (EV-N3): the gate
alone sees one case of 40 fall from 100% to 40%, at 5 trials, in one run of three, and naming it
makes that two in three.

A suite too small to test does not pass for that reason. Any drop fails when luck could explain
even the loss of all the baseline's passes, and a loss of more than half of the pass rate fails
when no drop could be caught reliably. Such a comparison has no bound on false alarms, and a
smaller drop in it can pass, with a warning.

Each pass rate has its 95% interval (Wilson). For an agent whose results do not vary, such as one
on a scripted model, `exact=True` (`--exact`) counts every fall as real.

The gate also fails when a case changed or was removed and `accept=` (the CLI's `--accept FILE`)
does not name it (amendment E5), and when a new or changed case passed none of its trials (EV-N2):
in the next baseline it could not fall, so it would guard nothing. `accept_failing=`
(`--accept-failing FILE`) names a case that is meant to fail for now; accepting the change does not.
CI gates a suite of its own (`evals/gate.py`) against a committed baseline, and runs the gate on
four regressions planted on purpose, a prompt, a tool, a model and a cost change, which must turn it
red.

A comparison always prints what a mean trial of the compared cases costs, in dollars, tokens and
time, next to the pass rates; `max_cost_rise=` (`--max-cost-rise 0.2`) makes a larger rise of the
agent's cost fail (EV-N1). It has no test of luck behind it, and an unknown cost fails it.

A report names, for the agent and for each judge, the model asked for, every model that answered,
a digest of the settings and the days of the first and last reply, all read from the logs (E6). A
comparison warns when a judge's snapshot is not the one that graded the baseline, and when a judge
runs on the model it judges. `meshloop.evals.calibration` measures a judge against a person's
labels: agreement, Cohen's kappa, and how often it passes what a person failed, each with its 95%
interval. It refuses fewer than 50 labels, or fewer than 10 of either verdict. A label belongs to one
answer, and the next run of a suite has other answers under the same case and trial, so the sheet
carries a key of each answer and labels whose key is not the report's are refused.

### Replaying a recorded run

`meshloop.evals.replay` runs today's agent on a recorded run, with the log in the place of the
outside world (E3). A copy of the agent runs on a journal in memory. Its provider (its token count
too), its toolbox's `run`, the tools' checks (`verify`), its hooks, `approve`, an agent used as a tool,
the age of a key and the wait before a restart are replaced by stand-ins that read the log: the
model's replies, summaries and failures, what each tool returned, spent and stopped, what its check
found, what a person decided, reported or raised a limit to. Everything else is today's: `_decide`,
the fold, `prompt.build_request`, the tools' schemas, flags and argument checks. Every parameter of `Agent` and `Tool` is placed as kept or replaced, and every
event as compared or not, and tests walk the signatures and the event union, so a new one is placed
on purpose. A log that holds an event the replay does not know is refused.

It finds two kinds of difference:

- **What is sent.** Requests are compared as the lines `prompt.render` writes, plus one for the
  settings of the call. A difference names the part, the byte, the JSON field and the model calls.
- **What is done.** The two logs are compared event by event, without times, random ids and costs.
  The first event that differs is the divergence. A loop that asks for something the log has no
  answer to (another model call, a call that never ran) stops there: nothing is made up. When the
  loop goes where no event of the log fits, the result says that the replay lost its place, and
  is not ok: the agent decides otherwise there, or the log does not say enough. Side
  effects that took turns and would now start together are a difference too, read from the setting,
  since the two logs may look alike.

A log holds no requests: only the system prompt, and one hash (`prefix_hash`) for each call. So a
bare log can show that the tools changed, not which one, and never a change of `temperature` or of
the prices; the result lists what it could not check. What a call set aside before it ran
(`reserved_usd`) is in the log, so a changed `max_cost_usd` is a note, for each tool that the run
called. It is a difference when other calls would run because of it: calls of such a tool are
then not held to when they ran, but start as today's agent starts them. The same goes for a changed
`max_parallel_tools`, which only a golden case knows. A **golden case** (`Golden`) is one JSON file
with the log, the lines of every request, and the settings that show in neither
(`evals/_settings.py`), so it names them all. Two of those settings are acted on: a result is cut at
today's `max_output_chars`, and the recorded tokens are charged at today's prices, so a budget that
would now stop the run does. When the cost did not come from the old prices alone (a router reported
it), it counts as recorded and the result says that the budget was not checked. A test changes every
setting that a replay keeps, one by one, and each must show as a change, a step or a note.
`Golden.record` replays the log first and refuses an agent that does not reproduce it.
`evals/golden_runs/` holds seven, made with the scripted model, and CI replays them (`python -m
evals.golden`) with four changes planted on purpose.

What a replay cannot show: how a real model reacts to a changed request. The replies are the ones it
gave to the old one, so a changed prompt is reported as changed, never as better or worse. It also
does not run a tool's code, a hook, `approve`, or the provider's translation of the request. A run
whose end only its process knew (a thread that outlived its timeout, a restart that a hook blocked)
is refused by name. One that waited for an agent used as a tool replays from its own log, which says
that it waited, what for, and what came back; the agent behind the tool is not run, the result says
so, and names its runs, which can be replayed by themselves. A golden case also says when that agent
changed. A run that crashed is not refused: the tests replay every row of the conformance table, and
runs of agents made at random (`tests/sdk/test_evals_replay_random.py`), cut off after each of their
records, as they are and after another process went on with them. So are runs whose agents, paid
calls and slow reads were each at another point when their process died, and runs whose side effects
ran side by side (`sequential_side_effects=False`) as it did. The log says where another `arun` went
on (`run_resumed`), so the replay does what each one did, up to where that one ended, and then goes
on in a new one. In four cases a replay can still call a run changed though nothing changed. A
development version wrote logs before that event existed, and the log of such a run does not say
where a crash was, among its agents or paid calls. And a read that names no `max_cost_usd` can
report a cost while calls run beside it, that cost can end the budget, and the process can die
before the read ends: the log does not say whether the read had begun by then or a hook spent it.
That happens with the default settings too. And with `sequential_side_effects=False` the log does
not always say how far each of the calls side by side had come when the budget, a cancel, a hook's stop
or a crash ended the others (4 of about 5,000 runs made at random). Last, workers whose agents have different
budgets can drive one run in turn. A log holds the limits that its run started with and each raise,
not the stricter ones that a later worker had, so where such a worker stopped at its own budget, a
replay finds another step there. What a replay prints goes into a CI log, so registered secrets and
texts shaped like one are hidden in it. `scrub=` scrubs an input one marked part at a time, so the
marks on text from outside stay on the text they were on.

## Where each layer plugs in

| Layer | Extension point |
|---|---|
| 2 Tools + MCP | `Tool` subclass for schema-defined tools; `Toolbox`; `meshloop.mcp.MCPClient` and `ToolPolicy` for the tools of any MCP server |
| 3 Durability | the `Journal` and `LeasingJournal` protocols (`SqliteJournal`: fenced leases on one machine; Temporal); `tool(verify=...)`, a check of a side effect against the outside system (`meshloop.verify`) |
| 4 Context | building the request from the log (`prompt.build_request`); `Agent(max_context_tokens=...)` stops before a request that is too long, and `Agent(offload_over_chars=...)` keeps long tool results in the log and pages them back (`meshloop.context`, ADR 0009); `Agent(compaction=...)` replaces old turns by a summary in the prompt (ADR 0011); long-term memory in `meshloop.memory`: the `Memory` protocol, `memory_tools`, `MemoryContext`, `remember_run` (ADR 0006) |
| 5 Evals | `meshloop.evals`: `Grader` subclasses (`reads_world` says whether a verdict needs the trial's world) and `@grader` functions, `Suite(world=...)` for final-state checks, the `TrialStore` protocol for other stores; `FakeLLM` for deterministic runs, `FakeLLM.from_records` for the replies of a stored one; `Golden` and `replay` for recorded runs |
| 6 Security | `Hooks.before_tool` (a text blocks a call, `StopRun` ends the run); `Hooks.on_tool_result` (rewrite a result before it is stored and sent); secrets in tool errors, in verdicts and in the lines that log either are masked by shape, and registered values (`meshloop.secrets`) in every line meshloop logs; `meshloop.net.guarded_client` bounds where a tool's requests go; `meshloop.net.guarded_transport` does so for an MCP client and any library that makes its own client; `meshloop.guard.TaintGate` asks for a person when outside text (an MCP server's descriptions included) may have steered a side effect, with `Agent(guard=)`; `meshloop.sandbox` runs model-written code in a locked-down Docker container (ADR 0010) |
| 7 Cost + caching | `Price` and its `tiers`, provider-reported cost, `cost_by_model`, `Usage.cache_read_tokens` and `cache_write_tokens`, `cache_hit_rate`, `prefix_breaks` and `prefix_break_causes`; a provider's `cache_ttl` and `cache_minimum` |
| 8 Observability | `Hooks.on_event` / `on_event`: every event, in order, at most once. A crash between storing an event and calling `on_event` loses that call, and a resume does not repeat it: dedupe on `(run_id, seq)` and read the journal to catch up. Every observer sees each event, even when one raises. The JSONL journal is the run log: read it with `JsonlJournal.load`, since each line ends with a `crc` key that `load_record` alone refuses. `meshloop.otel` (`pip install 'meshloop[otel]'`): `OpenTelemetryHooks` traces a run live and `export_run` traces its stored log, through the same fold, one trace per run, whose one root is a zero-length run span that every other span hangs from; every span's id comes from the log, so the process that goes on with a run sends the run span and the segments again, those of the agents it ran as tools too, and an export (`export_with_children`) repairs a trace that a kill cut short; a child run links to the call that started it; tracing that hangs costs a run one `timeout_s` for its exporter and one for its journal, not one for each hang; each model call's span carries what the call cost under `gen_ai.usage.cost` and `operation.cost`, so a backend's sum over a trace is what the run's model calls cost, and what a tool spent, or still has reserved, is on that call's spans as `meshloop.usage.cost_usd`: the two together are the whole cost of a run that has ended (ADR 0004, which says when the live spans can differ from the export's) |

Proof for layer 8: "on_event is called at most once per event, even across a crash".

## Guarantees and their proofs

Each row of [PROOFS.md](PROOFS.md) is a claim and the tests behind it. `python scripts/proofs.py`
writes the file only when every one of those tests passed, and CI runs `--check`, which fails when
the file no longer matches the tests. No proof in PROOFS.md rests on a test that is skipped without
the `anthropic` extra: the claims whose tests need it are tagged `env="anthropic"`, and CI's job
with the extra proves them (`proofs.py --check --env anthropic`). The MCP interop claim needs the
official MCP SDK, which the `interop` group installs, and the OpenTelemetry claims need the
OpenTelemetry SDK, which the `otel-test` group installs, so the CI step that runs `--check` installs
both groups and the `otel` extra. A proof test that needs a service only one CI job has is in that
job's environment: the one its marker names (`proof(claim, env="postgres")`), or else the service
its `integration("postgres")` mark names. The postgres job proves those with
`proofs.py --check --env postgres`. The `security` workflow's sandbox job proves the one claim that
needs Docker, that a real container holds, with `--env docker`. A skipped test proves nothing there,
so that job cannot pass without a container. PROOFS.md does not list these claims yet, since it lists
the default environment's claims only.

A proof that passes whatever the code does proves nothing, so the headline claims are checked
against planted bugs. The headline claims are the rows of the table below: the guarantees this
document makes. `scripts/mutants.py` holds 2 to 5 mutants for each, each one exact edit of the
code the claim rests on (two decision steps swapped, a fence check dropped, a reservation left
out of the money fold, the run span sent with random ids), unless its `UNPLANTED` list says why
no mutant can tell the claim's tests apart (the documents' examples, interop with the official
MCP server, SQLite's own atomic commit, and, until the MCP rewrite lands, the MCP transports;
default taken 2026-12-26, owner to confirm). Other claims of PROOFS.md may have mutants too. The
script plants each in a temporary copy of the repository and runs that claim's proof tests,
which must fail, and records each outcome in `scripts/mutant-outcomes.json`, with a hash of what
the mutant plants (its claim, file, old and new text). PROOFS.md is written from that record:
each claim's "Mutants" cell reads "killed k/n", and a claim whose tests let a mutant survive, or
whose mutant was never run, reads "holds (weak)", even though its tests pass. An outcome whose
hash no longer matches its mutant was found for another mutant (one since retargeted or
edited), so it counts as never run.
The `mutants` workflow runs `mutants.py --check` nightly and on demand, not on every push, since
it runs the proof tests once per mutant (default taken 2026-12-26, owner to confirm); it fails
when a mutant survives or the record no longer says what the run found. On every push,
`tests/sdk/test_mutants.py` checks that each mutant can still be planted, that each has a
recorded outcome for the mutant as it is now, and that every headline claim has its mutants or
its reason. A mutant that
survives means a weak test: the test is strengthened until it dies, never the mutant deleted.

| Guarantee in this document | Proof row in PROOFS.md |
|---|---|
| Every run ends in a stop reason, never in an exception or a hang, apart from the known limit in [Tools](#tools) ([Stop reasons](#stop-reasons-and-exceptions)) | 30+ failure cases end in a defined stop reason; 0 hangs, 0 crashes |
| A finished run is a pure replay ([Replay and resume](#replay-and-resume)) | a finished run is answered from its log, with no model or tool call |
| A resume never repeats work the log records | a crash at any write resumes without repeating work the log records |
| A resume needs the configuration and input that started the run | a run continues only with the configuration and input that started it |
| A resume runs under the stricter limits | a resume runs under the stricter of the logged limits and its own |
| A model call is written down before it is sent ([The loop](#the-loop)) | no model call is sent before the log has stored its request |
| A run goes on past a limit only when the caller raises it ([Raising a limit](#raising-a-limit)) | a run that a limit ended goes on only when the caller raises that limit, and repeats nothing |
| A run whose conversation did not fit goes on once it has room ([Raising a limit](#raising-a-limit)) | a run that ended context_full goes on with a larger limit, or with compaction when a summary can make room, also when it never had a limit and its server refused the request, and it repeats nothing |
| No run makes more tool calls than it may ([The decision order](#the-decision-order), step 7c) | no call of a reply that passes max_tool_calls runs, whoever continues the run |
| `StopRun` ends a run from a hook or a tool ([Stopping a run](#stopping-a-run-from-a-hook-or-a-tool)) | StopRun from a hook or a tool ends the run with its reason, and no later call starts |
| A generator's `StopRun` outlives its cleanup ([Stopping a run](#stopping-a-run-from-a-hook-or-a-tool)) | a StopRun that a generator yielded stops the run even when its cleanup fails, yields again or hangs |
| A hook that hangs does not hold a run ([Time limits on hooks](#time-limits-on-hooks)) | a hook or approve() that hangs ends in a clear outcome and lets go of the run's lease |
| A bug in `on_tool_result` asks nobody what a call did ([Stop reasons](#stop-reasons-and-exceptions)) | a bug in on_tool_result never turns a known side effect into an unknown outcome, and no later call starts |
| An answer of the wrong shape gets another try ([Settings](#settings-and-the-fingerprint)) | an answer of the wrong shape goes back to the model at most output_retries times, and the message quotes none of it |
| A person's no carries its reason ([Approvals](#approvals)) | a person's no reaches the log with its reason and who gave it, and the model reads the reason |
| Every pause is one record ([Approvals](#approvals)) | every pause ends the log with one run_paused, also a second pause of the same turn |
| A provider outage leaves the run open; the breaker ends a turn after 5 requests | a provider outage leaves the run open; 5 requests for one turn with no reply end it |
| The decision order ([The decision order](#the-decision-order)) | the decision order is pinned: every step is reached, and where two steps could both decide, the earlier one does |
| Side effects of one reply never overlap ([The decision order](#the-decision-order), step 10) | the side effects of one reply run one at a time, in the order asked, and none starts after one whose outcome is unknown |
| The context limit stops a run before the provider does ([The context limit](#the-context-limit)) | a request is sent only when it and the room for its reply fit max_context_tokens: by one token per byte, by the provider's count, or by a careful estimate that a warning names |
| A full run with small turns gets its summary ([Compaction](#compaction)) | a run that would end for want of room asks for a summary of fewer turns when the call for more does not fit, and leaves no turn with signed reasoning behind it |
| One reply that is no summary does not end a full run ([Compaction](#compaction)) | a run that would end for want of room asks for its summary again after a reply that was empty, a tool call or cut off, at most 3 times for a turn |
| Compaction shortens the prompt only ([Compaction](#compaction)) | compaction shortens the prompt and never the log: every turn it summarized is still there, word for word |
| A resume after a compaction sends the same bytes ([Compaction](#compaction)) | after a compaction, a resumed run sends the request the first one would have sent, byte for byte |
| A crash around a summary repeats no side effect ([Compaction](#compaction)) | a crash at any record of a run that compacts does no side effect twice, and pays for at most one summary more |
| A summary does not hide a repeated side effect from the loop check ([Compaction](#compaction)) | after a summary, the same side effect asked for again still counts as a loop, and a result that is read again because the summary took it out does not |
| A side effect that a summary hid is not done again in ignorance ([Compaction](#compaction)) | a side effect that a summary took out of the conversation is not done again before the model has read its earlier result, also when the new call leaves out, adds or spells out an argument, and wherever the run crashed |
| A long tool result is kept whole ([Tools](#tools)) | a tool result stored whole in the log is read back exactly, and a crash after it is stored never runs the tool again |
| The budget bound ([Budget reservations](#budget-reservations-and-crashes)) | spend stays within the budget plus the last call's worst case, crashes included |
| Paid calls that wait their turn see a spent budget ([Budget reservations](#budget-reservations-and-crashes)) | once the budget is spent, no call of the reply that is still waiting for its turn starts: only those already running go on |
| What a tool reports survives its process ([Usage and cost](#usage-and-cost)) | what a tool reports while it runs is in the run's log at once, and counted once, so a process killed later in that call loses none of it |
| A write that fails loses no cost ([Usage and cost](#usage-and-cost)) | an open run counts each cost that its tools and agents report in this process, and once, also when a write of its log failed, in the log or not, and when another process wrote the raise that opened it again |
| A tool's own bound is counted before it runs ([Budget reservations](#budget-reservations-and-crashes)) | a call whose tool says the most it can cost counts for that until it has ended, so a crash in it, or calls beside it, pass the budget by at most one such call |
| Agents side by side share a budget ([Agents that call agents](#agents-that-call-agents)) | agents that run side by side together pass the budget of the run that called them by at most one model call, as one agent alone would |
| Agents that wait keep their money, and the rest waits ([Agents that call agents](#agents-that-call-agents)) | an agent that waits for a person keeps what is left of its share, and no other call of that reply starts or goes on until it is done, so agents that wait add nothing to that one call |
| A crash gives no share out twice ([Agents that call agents](#agents-that-call-agents)) | a process that dies while agents run side by side has their shares given out once: the next one goes on with what each of them holds by its own log, before any other call of that reply |
| A cancel reaches the agents a crash left open ([Agents that call agents](#agents-that-call-agents)) | a cancel after a crash ends the agents that a run had started, those that only read too, and the run's cost holds what they had spent |
| An agent run as a tool does its work once ([Agents that call agents](#agents-that-call-agents)) | an agent run as a tool does its work once: a pause, an outage, a crash or a failure of its run never starts a second one |
| A child's spend is in its parent's budget ([Agents that call agents](#agents-that-call-agents)) | what an agent run as a tool spends counts in the budget of the run that called it, however its run ends |
| `TaintGate` holds across a hand-over ([Agents that call agents](#agents-that-call-agents)) | outside text that one agent read still stops a side effect of the agent it hands a task to, until a person decides |
| One driver per run ([One driver per run](#one-driver-per-run)) | two callers that reach the same step perform it once |
| A log no run could have written is refused, and the agent never writes one ([The log](#the-log)) | a log no run could have written is refused, and the agent never writes one |
| A cut-off side effect is never run again blindly ([Side effects](#side-effects-and-crashes)) | a side effect cut off by a crash is never run again blindly |
| A failed side effect is an ordinary error only with proof that nothing was done ([Side effects](#side-effects-and-crashes)) | a side effect that fails without proof that nothing was done is never handed to the model as an ordinary error |
| What only looks like such a proof is none ([Side effects](#side-effects-and-crashes)) | a request that failed after a redirect or that its SDK had sent before, a group of failed tasks, and a file error that is not about one operation of the tool's own are not read as proof that nothing was done |
| A proof is about one step, and the call may have done another ([Side effects](#side-effects-and-crashes)) | a refusal or a failed connection is an ordinary error of a side effect only when the tool says that its one act is its last step (acts_last=True); of any other tool it leaves the outcome unknown, however the tool is written |
| A call that waits for its agent starts again, and only if it may ([Side effects](#side-effects-and-crashes)) | a tool that had acted before the agent it asked waits for a person is not started again: the run asks what happened, unless every tool on the way may run twice |
| What a tool does after such a wait is done once ([Side effects](#side-effects-and-crashes)) | a tool of your own that had waited for an agent goes on with a new start in the log, so what it does after the wait is done once: a crash or a lost answer there is a question to a person |
| A cut-off call runs again only while its receiver remembers its key ([Side effects](#side-effects-and-crashes)) | a cut-off call is not run again once its receiver may have forgotten the call's idempotency key: the run asks a person instead |
| A decision belongs to one run, and never changes ([Approvals](#approvals)) | a decision belongs to one run's log and can be repeated but never changed |
| A tool's failure becomes a result and does not stop the run, apart from the known limit in [Tools](#tools) | a tool's failure becomes an error result the model can read |
| URL secrets in tool errors are redacted from what is stored, sent and logged ([Tools](#tools)) | a secret in a URL in a tool's error reaches neither the model nor the log |
| A long error is searched only up to a limit, and a secret at that point is not shown in part ([Tools](#tools)) | no part of a secret at the point where the search of a long error ends is stored, sent or logged |
| Redaction cannot stall the event loop ([Tools](#tools)) | removing the secrets from an error takes time in proportion to its length |
| Secrets in a verifier's error are redacted from its verdict and the process log ([Tools](#tools)) | a secret in a verifier's error reaches neither its verdict nor the log |
| A registered secret is masked in results, errors and meshloop's log lines ([Tools](#tools); ADR 0010, I) | a registered secret that a tool returns or raises never reaches the model, the run's log or meshloop's own log lines |
| `TaintGate`, value mode: a value copied from outside text needs a person (ADR 0010, J), with `Agent(guard=)` | the taint gate asks for a person when a value copied from outside text (4 characters or more, or any number or enum value) is in a side effect's argument, on a resume too |
| `TaintGate`, value mode: an address or account no trusted text spells out, or a call with nothing to check, needs a person after outside text (ADR 0010, J) | after outside text, the taint gate's value mode asks for a person about an address, a URL, an IBAN or a number of 9 digits or more that no trusted text spells out, and about a call with nothing to check |
| `TaintGate`: what an untrusted MCP server says of its tools is outside text (ADR 0010, J) | the taint gate counts the descriptions and schemas of an untrusted MCP server's tools as outside text from the first turn on, save for one plain word, an enum choice or a short number |
| `TaintGate`: a server cannot switch the gate off by changing its tool while a run waits ([MCP](#mcp)) | the description that a waiting run started with stays outside text for the taint gate when its MCP server changes or removes that tool |
| `TaintGate`: a server's description is outside text for the next agent too (ADR 0010, J) | a task handed to another agent counts as outside text there once an untrusted MCP server's descriptions stood in front of the agent that wrote it |
| What each mode of `TaintGate` stops, and what it holds up, is counted ([the table](tests/injection/RESULTS.md); it measures the gate, not a model) | the scripted injection suite gives the committed table: how many attacks each mode of the taint gate stops, and how much honest work it holds up |
| `TaintGate`: a page cannot clear its own value by having a trusted tool repeat it (ADR 0010, J) | a trusted tool that repeats what the model asked it, or fails, vouches for no copied value |
| `TaintGate`, run mode: after outside text, every side effect needs a person (ADR 0010, J) | in run mode, the taint gate asks for a person about every side effect asked for after the run read outside text |
| `TaintGate`, run mode: handing the work to an agent without a gate does not get round it (ADR 0010, J, which says what no gate above can see) | in run mode, after outside text, a person is asked before a task goes to an agent that can, itself or through an agent below it, call a read-only tool with a URL argument that no gate checks |
| Marked outside text cannot end its own mark (ADR 0010, K) | outside text cannot end its own mark |
| `DockerSandbox` runs model-written code locked down, and removes the container (ADR 0010, L, which says when one can be left) | the sandbox asks Docker for a new container with no network, no privileges, a read-only root and limits, and removes it after a normal end, a timeout and a cancel (checked with a stand-in for Docker) |
| Requests only grow, and every prefix break is counted ([Cache safety](#cache-safety)) | each request starts with the previous one byte for byte, and each break is counted |
| Cache token counts are kept exactly ([Usage and cost](#usage-and-cost)) | cache read and write tokens survive the server, the log and a replay exactly |
| A budget through the inferroute preset needs no prices ([Usage and cost](#usage-and-cost)) | a run through the inferroute preset takes a budget without prices and logs each call's routed model and reported cost, streamed or not |
| Two run ids never share a file ([Journals](#journals)) | two run ids never share a log file |
| A worker paused past its lease is fenced out (`SqliteJournal`, [The lease](#the-lease)) | a worker paused past its lease is fenced out: none of its writes land, so it never repeats a side effect that the run's new driver already ran |
| `kill -9` during appends leaves a clean SQLite log | kill -9 in the middle of appends leaves the SQLite log a clean prefix that holds every acknowledged record |
| A flipped bit in a JSONL log is never a different event | a flipped bit in a JSONL log is a LogError, never a different event |
| A flipped bit never changes what a JSONL or SQLite log says ([Reading](#reading-torn-lines-and-checksums)) | a flipped bit in a JSONL or SQLite log gives the log as it was, a clean prefix or a LogError, never a changed log |
| `kill -9` at any moment, and a resume, repeat no side effect ([The random-kill suite](#the-random-kill-suite)) | an agent killed with SIGKILL at any crash point, or at a random moment, and resumed repeats no side effect, uses no wrong key, and gives the right answer from a valid log |
| The same for an agent that runs another one, with summaries and a raised limit ([The random-kill suite](#the-random-kill-suite)) | an agent that runs another one, summarizes its old turns and has its limit raised, killed with SIGKILL at any crash point or at a random moment and resumed, repeats no side effect, loses no result and counts what each child run cost once |
| A scan continues every open run once ([Recovery](#recovery-after-a-crash)) | after a crash, one scan continues every open run once, and two scans never drive one twice |
| A run that kills its process cannot stop recovery ([Recovery after a crash](#recovery-after-a-crash)) | a run that kills its process stops the recovery of no other run, and is set aside after 3 pickups in a row with nothing done |
| A record of a call that starts, or of its cost, hides no run that kills its process ([Recovery after a crash](#recovery-after-a-crash)) | only something done starts the count of a run's pickups again, in the run or in an agent it runs: not that a call starts, and not what it costs |
| One long run does not hold up the others after a crash ([Recovery after a crash](#recovery-after-a-crash)) | after a crash, the runs that may have caused it go on one after another, each as soon as the one before has got something done, also when several workers scan at once; and no run is set aside while a worker drives it |
| One long step of a healthy run does not either ([Recovery after a crash](#recovery-after-a-crash)) | a healthy run that takes hours over one step holds up the runs that may have caused a crash for 10 seconds, and for 10 minutes, counted once for all of them, those that the next crash would set aside |
| No run is set aside for what another one did ([Recovery after a crash](#recovery-after-a-crash)) | a run is set aside only after a crash that no other run of that scan can have caused: beside another run, the pickup that would do it does not count. The exception is a run that was alone, and had got nothing done when its time for that was over |
| The crashes of one run use up the requests of no other ([Recovery after a crash](#recovery-after-a-crash)) | a run whose model has nearly used up its 5 requests goes on alone, before the other runs of a scan: until its time for that is over, no crash of another run takes its last request, or sets it aside for those that died, also when they were sent by an agent with a journal of its own |
| One model or journal that never answers does not stop recovery ([Recovery after a crash](#recovery-after-a-crash)) | one that never answers does not stop a scan with `at_once` of 2 or more: the runs whose model has few requests left hold up the healthy ones for 60 seconds, all of them together, and the journal that an agent has for itself for 5 seconds, each with a WARNING |
| A deploy that changes an agent is named by the runs that wait for it ([Recovery after a crash](#recovery-after-a-crash)) | a run that waits for an agent that a deploy has changed is in the list of `deploy_check`, also when that agent's run had ended at its budget. Scans go on with the other agents that it waits for, and when none can go on, they leave it alone after one try, with a WARNING, so its log does not grow. A cancel ends it once that agent's run is over |
| A crash loop of the worker ends no open run ([Recovery after a crash](#recovery-after-a-crash)) | a worker that dies again and again soon after each start ends no open run: a scan waits longer each time before it repeats a model call that ended with its process, and sets the run aside before the last one |
| Nobody is asked about a child agent that never started ([Agents that call agents](#agents-that-call-agents)) | nobody is asked what an agent run as a tool did when the journal it shares with the calling run says that its run never began and the calling run stops: after a raise of the budget it starts, and a cancel ends it. With a journal of its own a person is asked |
| A frozen process that wakes up after a stop starts no agent ([Agents that call agents](#agents-that-call-agents)) | a cancel, a hook that stops the calling run, or its spent budget keeps an agent run as a tool, one that acts and shares the journal, from beginning later: a process that was only frozen, and wakes up to start it, finds a run that is over and does nothing |
| A stop that is cut off half way leaves no agent that acts ([Agents that call agents](#agents-that-call-agents)) | when a run stops before an agent it runs has begun, a crash or a refused write at any point of the stop leaves no agent that may act: neither a scan nor an arun of that agent makes it act, and nobody is asked |
| No new step begins below a cancelled run ([Agents that call agents](#agents-that-call-agents)) | once a cancel is in a run's log, an agent below it that goes on by itself, by a scan or by an arun of its own, and every agent that this one runs, end before their next step, also when the cancel died before it reached them |
| A cancel outlives the process that got it ([A cancel](#a-cancel)) | a cancel is in a run's log while the step that it found at work still runs, and before an agent of the run ends for it: when the process dies then, the next one ends the run as cancelled and starts nothing new |
| A cancel loses no result ([A cancel](#a-cancel)) | a cancel that cannot be written to the log takes no result with it: what the step at work gave is stored, the cancel is written once at most, and the run ends as cancelled |
| A cancel stops the reply it comes in, whoever sets the event and however ([A cancel](#a-cancel)) | once a run was told to stop, no other call of that reply starts and nobody is asked about one: also when another thread sets the event, in asyncio's debug mode too, and when it is cleared again while the step works |
| A run is let go once its cancel is written ([A cancel](#a-cancel)) | arun lets go of a run only once its cancel is written: the end of a step cuts off neither that write nor an observer that is shown it, and task.cancel(), once or again, only the observer and a write that takes longer than 5 seconds, so the next arun finds a whole log |
| A program that stops at once leaves a run that ends ([A cancel](#a-cancel)) | a program that sets the event and cancels its tasks right after leaves a run whose log says that it was told to stop, or a WARNING within 5 seconds that it does not, and what a tool had done by then is in the log too |
| An agent in an event loop of its own is told to stop too ([A cancel](#a-cancel)) | an agent that a sync tool drives in an event loop of its own has its caller write the cancel in the caller's loop, waits no longer than 5 seconds for it, and writes nothing to the log of a run that arun has left |
| A replay notices a loop that forgets a cancel ([A cancel](#a-cancel)) | a replay says so when today's loop no longer writes down that a run was told to stop, forgets it after a restart, pauses all the same, or starts another call of that reply |
| A replay tells a run to stop where it waits last ([A cancel](#a-cancel)) | a replay tells a run to stop at the last thing that its step waits for, also before a call starts again and while a tool's check looks, and says so when today's loop then starts a call or leaves the run open |
| A replay does not blame a healthy run that was cancelled ([A cancel](#a-cancel)) | a replay finds a cancelled run of today's loop unchanged, wherever its log says that it was told to stop: as agents wait, as a call runs again, and when the process died then too |
| A healthy agent is not given up on ([Agents that call agents](#agents-that-call-agents)) | an agent run as a tool that gets something done between two deaths of its process is started again however often they come, and a person is asked once 3 starts in a row got nothing done |
| A question that a log answers needs no person ([Recovery after a crash](#recovery-after-a-crash)) | a run that asks a person only what agents of it did goes on with a later scan once the runs of those agents have ended, and one that asks about any other call too waits for the answer |
| A stop that only one worker knew of stops nothing ([Agents that call agents](#agents-that-call-agents)) | a stop counts only once a log says so: when a worker with a spent budget dies while it stops a run, a worker without a budget goes on with that run and its agent, and once the end is stored none does |
| A side effect can be checked against the outside system ([A check for a side effect](#a-check-for-a-side-effect)) | a side effect whose tool has a check is checked after it ran and before a person is asked, and a call whose verdict is in the log is never checked or run again |
| A check cannot cause a second side effect by being asked too early here, nor be overruled in silence ([A check for a side effect](#a-check-for-a-side-effect)) | a check is never asked while an attempt of its call still runs in this process, and where a tool and its check disagree a person decides |
| A storage failure is a `StorageError`, and the run resumes | a storage failure raises StorageError, and the run resumes once it is fixed |
| Every golden log still loads and folds ([Schema policy](#schema-policy)) | every version 1 golden log still loads and folds |
| `on_event` is called at most once per event | on_event is called at most once per event, even across a crash |
| No error message of OpenAICompatible holds its key ([Providers](#openai-compatible)) | no error message of OpenAICompatible holds its API key |
| The examples in the package's page (`README-meshloop.md`) and in the docstring of `meshloop` run as written | the examples in the documents run as written |
| MCP tools run in an agent as meshloop tools, over stdio and Streamable HTTP, in both protocol eras ([MCP](#mcp)) | The tools of MCP servers on stdio and Streamable HTTP, in both protocol eras, run in an agent as meshloop tools |
| A redirect in the place of an answer says nothing about a side effect ([MCP](#mcp)) | an MCP server that answers a side effect with a redirect leaves its outcome unknown, and the redirect is not followed |
| A side-effecting MCP call cut off by a dead connection or a timeout is never repeated ([MCP](#mcp)) | A side-effecting MCP call that is not idempotent, cut off by a dead connection or a timeout, is never repeated: the run pauses with outcome_unknown |
| An MCP call that breaks the tool's schema is not sent, and a result that does is an error ([MCP](#mcp)) | an MCP call whose arguments do not match the tool's schema is never sent, and a structured result that does not match reaches the model as an error |
| A pinned MCP tool that changed is refused ([MCP](#mcp)) | once the client has seen that a pinned MCP tool changed, it is never called, and its new text never reaches the model |
| The MCP client works with the official MCP Python SDK server ([MCP](#mcp)) | meshloop's MCP client works with the official MCP Python SDK server |
| An eval that crashed resumes without buying a reply twice ([Evals](#evals)) | a crashed eval resumes without buying any model reply twice |
| An eval counts what the agents below its agent spent, also in a trial that was cut off ([Evals](#evals)) | a suite's budget and report count what a trial's agent and every agent it runs (as_tool, arun(parent=ctx)) have spent, each once, also when a budget stop, a timeout or a SIGKILL cut the trial off inside one of them |
| A suite without a world overruns its budget by at most one model call per running agent ([Evals](#evals)) | a suite without a world overruns its budget by at most one model call per agent running at once |
| A provider outage is never an agent failure, and a missing token count is never zero ([Evals](#evals)) | an eval never counts a provider outage as an agent failure, and never reads missing token counts as zero |
| A report's pass@k and pass^k are exact ([Evals](#evals)) | pass@k and pass^k are the unbiased estimators: exact over every way to pick k trials |
| The eval gate catches a collapsed case, a weakened grader and a deleted case ([Evals](#evals)) | the eval gate fails when one case falls from every trial passing to none, when a suite too small to test loses more than half of its pass rate, and on a changed or removed case unless it is accepted |
| The eval gate does not cry wolf, and says what it can see ([Evals](#evals)) | the eval gate fails an unchanged agent that passes 80% or 90% of the time in at most 5% of comparisons (measured at 4x3, 40x5, 40x10 and 40x1 cases x trials), and catches the drop it says it can detect at least 3 times in 4 |
| Every pass rate has an honest interval ([Evals](#evals)) | a pass rate's 95% interval holds the true rate about 95 times in 100, averaged over true rates from 5% to 95% and counted exactly for 3, 5, 10 and 200 trials |
| CI gates an eval suite, and tests the gate itself ([Evals](#evals)) | the eval suite CI gates holds its committed baseline, and a planted prompt, tool, model or cost regression turns the gate red |
| A comparison can hold the cost ([Evals](#evals)) | a gate with a cost limit fails when a trial costs more than the limit allows, and when the cost is not known |
| A case that guards nothing is loud ([Evals](#evals)) | a new or changed case that passes no trial fails the gate until it is accepted as failing |
| A judge can be measured against people ([Evals](#evals)) | a judge's calibration gives the agreement, Cohen's kappa and the false-pass rate of a table worked out by hand, and refuses too few labels and labels of other answers |
| A recorded run replays for free ([Replaying a recorded run](#replaying-a-recorded-run)) | a recorded run, whole or cut off after any record, replays with no model call and no tool run and comes out as it was recorded, or is refused by name, but for the limits in DESIGN.md |
| A golden case names what changed ([Replaying a recorded run](#replaying-a-recorded-run)) | a golden case fails when the agent would now send another byte or its loop would decide differently, and names the part, the byte and the model calls |
| A golden case sees the settings that no log shows ([Replaying a recorded run](#replaying-a-recorded-run)) | a golden case does not pass in silence when a setting that no log shows changes: side effects that no longer take turns, a result now cut shorter and a price that would stop the run each fail it |
| Spending exactly the budget stops the run ([Usage and cost](#usage-and-cost)) | a run that spends exactly its budget stops at it, before the tools its last reply asked for |
| A model that charges more for longer prompts is priced and reserved at its steps ([Usage and cost](#usage-and-cost)) | a price with steps by prompt size charges and reserves each call at the rate of its own prompt, so the budget holds past a step |
| A prompt cache that reads nothing back is said aloud ([Usage and cost](#usage-and-cost)) | calls that repeat a prompt long enough to cache and read none of it back log one warning per model, with any provider, and none when nothing could have been read |
| A run that meshloop f4814ea paused (the products' pin) continues today ([Schema policy](#schema-policy)) | a run that meshloop f4814ea paused, today's meshloop continues to its end |
| Recalled facts enter through the log, so a resumed run sends the same bytes ([Memory](#memory)) | a run started with recalled facts recalls once: resumed in a new process after memory changed, it reads its facts back from the log and sends byte-identical requests |
| A keyed memory write is stored once ([Memory](#memory)) | a keyed memory write is stored once, however many times it is retried |
| A keyed memory write is stored once on Graphiti without raw episode text | a keyed memory write is stored once even when Graphiti keeps no raw episode text (store_raw_episode_content=False) |
| A memory write cut off by a timeout runs again under its key | a memory write cut off by a timeout runs again with the same key and is stored once |
| Queued memory writes are never extracted twice | memory writes that queue behind each other in one turn finish without being extracted twice: a call cut off by its deadline is run again and waits for the same write |
| A memory outage never makes a run raise ([Memory](#memory)) | memory down is not the run down: a recall that fails or hangs at the start of a run starts the run with a recorded note that memory was unavailable, and the run answers |
| A backend's error text never reaches the log or the model | a secret in a memory backend's error never reaches the run log or the model |
| Recalling facts costs far fewer prompt tokens than carrying the history | with 40 past sessions, recalling 5 facts sends at least 10x fewer prompt tokens on a 2-call task than carrying the full history, and at least 3x fewer than carrying every past question and answer, and every fact the answer needs is still in the prompt |
| A run's OpenTelemetry trace comes from its log alone ([Where each layer plugs in](#where-each-layer-plugs-in), layer 8) | a run's trace comes from its log alone: exporting it later gives the same spans |
| The export gives the live hook's spans, across a pause and a resume | an exported run log gives the same OpenTelemetry spans as the live hook, across a pause and a resume in a new process |
| Every golden log exports through OpenTelemetry | every log the fix round can write exports without error: golden-v1 and golden-v1-shapes |
| A killed process costs a trace neither its root nor a parent, and an export repairs the rest (ADR 0004, "A killed process, and a process that takes over") | whenever a run's process is killed, the process that goes on with the run leaves a trace with one root and no orphan, and an export of the log completes it: each span under one id, the run's cost once |
| The same holds for the agents it ran as tools, unless such an agent has been changed since (ADR 0004, same section) | whenever a process is killed, the one that goes on with a run also leaves the traces of the agents it ran as tools with one root and no orphan, whether it had met them before or not, and export_with_children brings back every call and the run's whole cost |
| No agent's hook sends the run of another one, whose texts may be private; agents with the same model, prompt and tools count as one (ADR 0004, same section) | a run is traced only as its own agent would trace it: a takeover and an export send each run through its agent's hook, refuse a run of another agent, and leave out a child run whose agent has changed |
| A child run's trace is linked to its parent's (ADR 0004, "A run started by another run's tool call") | a run that another run's tool call started links to that call's span in the other's trace |
| Tracing that hangs does not hang a run (ADR 0004, "When a journal or an exporter hangs") | tracing that hangs, once or again and again, costs a run one timeout for its exporter and one for its journal, a hundredth of one for each hang after that, and never the run |
| Every conformance run's trace is complete (ADR 0004, "Is a trace complete?") | the trace of every conformance run is complete, live and exported: each model call, tool call, pause and stop in its log has exactly one span, under one root, and nothing else has |
| A trace has one root that backends can build it from; its cost keys add up to what the model calls cost (ADR 0004, "The run span and the backend cost keys") | every exported trace has exactly one root, the run span, and every other span hangs from it; the backend cost keys add up to what the run's model calls cost |
| A trace says which tool spent money (ADR 0004, "The run span and the backend cost keys") | what a tool call spent is on its spans: each attempt has its own part, what stays reserved for it is marked, and what it reports after its last span has a span of its own; the backend cost keys hold none of it |
| A trace accounts for the whole cost of a run that has ended (ADR 0004, same section) | once a run has ended, the spans of its model calls and of its tool calls add up to its cost, each amount once, whatever raises, crashes and processes it went through, and every run that its log says a call of it started links to a span that is there |

These guarantees have tests, but no proof row yet:

- the fsync rules, the F_FULLFSYNC default, torn lines and the `.torn` file ([Journals](#journals));
- the lease rules across processes, forks, NFS and file systems that cannot lock;
- an Agent's settings and a tool's flags are fixed once made;
- a decision must be `True`, `False`, an `Approve` or a `Deny`;
- at most `max_parallel_tools` read-only calls of a reply run at the same time;
- the idempotency key stays the same on resume, and a reused run id gets new keys;
- the rules for threads of sync tools past their timeout;
- the streaming rules ([Streaming](#streaming));
- AnthropicProvider's rules, including its redaction: its tests need the `anthropic` extra;
- data from the model never makes the fold raise;
- `aget` makes no writes and no calls;
- MemoryJournal is safe to share between threads.

## Non-goals

What the loop does not do, why, and what to do instead. The ways round that lean on the loop
(interrupt, hold, signal, replay) each have a test in `tests/sdk/test_controls.py`. (Default taken 2026-12-27, owner to confirm. meshloop has no queue, no
timer and no UI either: see [Recovery after a crash](#recovery-after-a-crash).)

- **Interrupting a running model call or tool.** `cancel=` stops a run before its next step and lets
  what is running end: a side effect that is cut off is one nobody can vouch for. (The log says at
  once that the run was cancelled: [A cancel](#a-cancel).) To stop waiting now,
  put `asyncio.timeout` (or a task you cancel) around `arun`. That leaves the log as a crash does: the
  lease is free, the lost request stays counted at its reservation, and a side effect that was
  running is put to a person. `arun(run_id=...)` goes on from there, and with `cancel` already set
  it ends the run.
- **Holding a run until later** ("not before nine o'clock"). It would be one more way for a run to
  be open, which every reader has to know. Raise an exception of your own in `before_tool`: no call
  of the reply has started, the run stays open, and the next `arun(run_id=...)` asks the hook again.
  A scan asks it again too, so leave such a run out with `where=` when that costs something.
- **Signals to a waiting run** (a webhook, a payment that arrives). The one thing a run waits for is
  a person's answer, and an answer can come from a program as well. Write the wait as a
  side-effecting tool that raises `OutcomeUnknown`: the run pauses, and the webhook's handler calls
  `arun(run_id=..., outcomes={call_id: "paid, receipt 81"})`, which the model reads as the result.
- **Continuing a finished run with a new question** (a session). A run is one question, and its end
  is final, so that it can be cached, graded and billed. Start a new run and put what it must know
  in the input: the last question and answer, or what `MemoryContext` recalls from the runs that
  `remember_run` stored. This costs the prompt cache of the old conversation.
- **Forking a run from an earlier step.** The copy would hold idempotency keys of the other run, and
  a refund that is in both histories happened once. Start a new run whose input says what is
  already done.
- **Recording and replaying a run's model calls as a mode of the loop.** The log is the recording.
  To try new code on it without paying, give a new run a `FakeLLM` made from the replies in the log
  (every `model_responded`, in order), and tools that only pretend.
- **Editing a call before approving it.** The log would show a call the model did not make, and the
  model would read a result for arguments it did not write. Send `Deny("...", retry=True)`: the model
  makes the changed call, and a person approves that.
- **Raising `loop_limit` of a run that ended.** See [Raising a limit](#raising-a-limit).

## Prior art

None of these ideas is new. What meshloop adds is one small runtime where each guarantee is
checked by tests, and the main ones have a proof row in `PROOFS.md`.

- **A run as a replayed log** is durable execution, as in Temporal, DBOS and Restate.
- **Step records for agents**: Pydantic AI Harness 1.0 (December 2026) stores each step in SQLite,
  marks a step cut off by a crash as `unknown_after_crash`, and warns on cache busts
  (`WarnOnCacheBusts`). The `tool_started` intent record here answers the same question.
- **Cache-stable prompts** (static content first, append-only history, a fixed tool list) were
  measured on hosted APIs in arXiv 2601.06007 ("Don't Break the Cache"), on vLLM harnesses in
  arXiv 2612.11419, and for compaction in arXiv 2612.28038.
- **Crash-testing agent frameworks** with real `SIGKILL`s: arXiv 2608.03836.
- **Fencing tokens** for leases: Martin Kleppmann, "How to do distributed locking" (2016).
