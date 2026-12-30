# Changelog

What changed for someone who uses meshloop, newest first. Until the first release, every
change is listed under "Unreleased".

## Unreleased

### Changed: a cancel outlives its process, and a healthy agent is not given up on

- A cancel (`arun(cancel=)`) that comes while a model call, a tool or an agent works is written to the log within about
  0.05 seconds, as `cancel_requested` (longer while another record is being written). Before, only the process knew of it until
  the step ended: when it was killed first, a scan went on with the run, which could pay again. Now whoever goes on
  with the run ends it as `cancelled` and starts nothing new. The log of a run that calls an agent says it before that
  agent ends. A write that fails takes no result with it: a WARNING says so, and it is tried again. If the process died
  before the write, the cancel is lost: `arun`'s docstring says what to do then (HL-13). A log that cannot be read
  back after such a failed write is asked for 5 times before the `arun` gives up.
- Any thread may set that event, also in asyncio's debug mode (every `unittest.IsolatedAsyncioTestCase`), and the
  caller may wait for it in another event loop: the run looks at it 20 times a second and never waits for it. Once it
  was seen set, clearing it changes nothing: leave it set until `arun` returns, and give the next run its own.
- The same for `MemoryContext.arun(cancel=)` while it recalls. An event that another event loop had waited for made
  the run start without its memory, with a WARNING that the memory had not answered. And an event that the app cleared
  after the recall was given up for it let the run answer without its memory: now it ends as `cancelled`.
- After a cancel `approve` is no longer asked about the other calls of that reply. They could not run any more.
- `arun` waits for the write of a cancel before it lets go of the run, also when its task is cancelled (`task.cancel()`)
  once or more often meanwhile, and lets an `on_event` that is shown the cancel finish, as with any other record.
- A program that sets the event and cancels its tasks right after leaves a log that says so. `arun` writes the cancel
  before it lets go of the run, for 5 seconds at most, and a WARNING says when it could not. The result of a tool that
  waits behind that write is stored too. README-meshloop.md shows such a program, and DESIGN.md says what a
  second `task.cancel()` can still lose.
- A sync tool may drive an agent in an event loop of its own (`asyncio.run`) and pass the cancel on. That raised a
  `RuntimeError`, or hung in asyncio's debug mode.
- A scan ends a run whose log says that it was cancelled also when the run, or an agent of it, waits for an approval or
  for the provider: nobody has to answer first.
- A replay no longer compares where the log says `cancel_requested`, since the moment it is written depends on the
  clock. It says "changed" when today's loop does not write it down at all, starts another call of that reply or the
  same one again, pauses all the same, leaves the run open, or goes on after a restart. DESIGN.md says what it
  cannot tell. The rest of what the run did is compared as before.
- A run whose agent (`as_tool`) was cut off 3 times paused with `outcome_unknown`, although the agent got further each
  time: 3 deploys during a long task were enough. Now a start after which the agent, or an agent of its own, got
  something done (a reply, a result, a person's part) does not count. After 3 starts in a row with nothing done a
  person is asked, as before, and the note says so. A tool that is not an agent keeps its limit (RT-13). When only
  scans go on with such a run, the person is asked too: a scan no longer sets it aside just before that.
- `scan` goes on with a run that asks a person only what agents of it did, once the runs of those agents have ended:
  their logs say it. Before, it finished the agents and left their caller waiting for good. A run that also asks about
  any other call, or for an approval, waits for the answer as before.

### Changed: a tool says whether it acts last

(Default taken 2026-12-30, owner to confirm.)

- `@tool(acts_last=True)`: the one thing the tool does to the outside world is its last step, and it tries
  that once. Only of such a tool is a refused connection or an HTTP 4xx an ordinary error. Of any other
  side effect it leaves the outcome unknown: an idempotent call runs again under its key, and any
  other waits for a person. Before, meshloop read the tool's source to find out whether something else had
  acted, and a review kept finding tools that had: a label printer got its label twice (T-26). That code,
  2,400 lines, is gone. **Tools with one request pause at a 4xx where they went on before, until they
  say `acts_last=True`**; the log line of such a pause names it.
- **A `ValueError` from a check at the top of a tool pauses the run too.** Which checks come before the first
  action was read from the source as well, with the same gaps. Raise `NothingDone` in a check, or put
  the limit in the signature: `cents: Annotated[int, Field(gt=0)]`. A file error is an ordinary error only
  of a tool that is `acts_last`.
- A tool that calls another tool, or an agent, no longer passes on that one's `NothingDone` as its own: it may
  have acted before the call. It counts as a refusal does, so `acts_last=True` makes it an ordinary error.
  A refusal out of a tool that does not act last stays unknown, whatever the outer one says of itself.
- **A tool that acts and then asks an agent is not started again when that agent waits for a person**, unless
  it is `idempotent` or `acts_last`: the outcome is unknown, and the run asks. Before, each look at the
  waiting run started it from the top, and a card was charged four times for one approval.
- **What such a tool does after the wait is done once.** Its second start is in the log now (`tool_started`,
  and `ToolContext.attempt` counts it). Before, a crash or a lost answer after the person's yes was read as "it
  still waits", so the next `arun` charged the card again; and a run whose agent had ended without an
  answer could wait for it for good. The age of the key counts too. A look at a run whose agent still waits
  for a person starts nothing any more, however deep that agent is. A run of an older version in which a charge
  after the yes was already lost still reads "it waits", so its next `arun` starts the tool once more: look at
  such runs before you upgrade.
- A tool that asks its agents in an `asyncio.TaskGroup` waits as any other. Before, the model read "unhandled
  errors in a TaskGroup" while a person was being asked.
- A replay of a read-only tool that had waited for two agents, one after the other, no longer says `CHANGED`.
  In a trace the start before the wait has a span of its own, with `meshloop.tool.waited` and no error.
- An `idempotent` tool is not started again by itself when it failed in another tool that it had called, and
  that one may not run twice: a person is asked.
- A decorator that fails by itself speaks for the tool that it is around, also when it calls that tool in a
  function of its own.
- A refusal of a request that the SDK of OpenAI or Anthropic had sent before (they retry twice unless told not to)
  is no proof: the first one may have been done.
- THREAT_MODEL.md says what an error of a trusted tool vouches for, and that a run's fingerprint leaves
  out the agents that it calls. ADR 0011 says when a run can end `context_full` although a summary could
  have helped.
- Tests: runs made at random whose summaries are cut off, filtered, declined or empty replay as recorded, and three
  more bugs are planted in the replay.

### Changed: agents that hand work on, and small gaps in what is asked

(Defaults taken 2026-12-29, owner to confirm.)

- Run mode asks a person before a task goes to an agent (`as_tool`) that can, itself or through an agent below it,
  fetch a URL with no gate that asks. Before, a page could have such an agent carry data out, unasked and with no
  warning (SEC-26; ADR 0010, J). In both modes a warning names the agent and the tool. `sinks={"researcher": []}`
  says that you looked: no question, no warning. An open run goes on; if it waits for such an agent, a person is
  asked first. **A recorded run in run mode that handed such a task on now replays as changed**, at that call.
- `always_ask=` also asks when the call leaves the named argument out: a refund with no amount can mean all of it
  (SEC-27). Its `Taint` has an empty `value`. **This holds up calls that ran before**: with
  `always_ask={"send": ["bcc"]}`, every mail without a bcc now waits for a person. The README's Security section says
  what to write for an argument that is harmless when it is missing.
- MCP: a redirect in answer to a side effect leaves its outcome unknown, as for every other client. Before, the model
  read "the call was not made" and could make it twice (T-24; ADR 0002). `MCPConnectionError.sent` is then true.
- The `security` workflow ran for the first time on 29 December 2026: no known vulnerability in the dependencies, and
  the sandbox held in a real container. Its `locked` job installs from `.github/ci-lock.txt`.
- `tests/injection/`: one more attack and two more honest tasks, 79 and 31. Value mode stops 67 and holds up 9, run
  mode 77 and 27. THREAT_MODEL.md had older counts in one row; a test compares them now (SEC-28).

### Changed: runs that kill their process, and workers that die in a loop

- `recovery.scan` sets a run aside after 3 pickups also when its tool reports a cost, has a `max_cost_usd`, is
  idempotent, or runs an agent that kills the process. Before, a record of a call that started, or of what it had
  spent, started the count again: the run was paid for at each scan, and the healthy runs beside it ended with
  `error`. Only a reply, a result, a failure that the process outlived or a person's part counts as something done now.
- A worker that dies again and again soon after each start no longer ends every open run whose model call was at
  work. `scan` repeats the first call that was cut off at once, and then waits 1 and 6 minutes (`outage_wait`)
  before it asks again. After 3 pickups the run is set aside, and `try_again` puts it back. So a scan can now leave a
  run alone after a second crash, or a second stop, in the same model call; `outage_wait=0` goes on with it at once.
  A run whose tool call started another run waits as long as that run (defaults taken 2026-12-29, owner to confirm).
- `scan` drives the runs that may have killed the last one after the others, as before, but starts the next one as
  soon as the one before has got something done, and not only once it has ended. They also wait at most 10 seconds for
  the healthy runs to get something done. One on its last pickup waits until no other run of the scan is at work, for
  10 minutes at most, and then goes on with a pickup that does not count: a run is set aside only for a crash that no
  other run of the scan can have caused (but for one that got nothing done in its time alone). A run whose model has
  one or two of its 5 requests left goes before all others, alone, so that no crash of another run takes the last one:
  that would end it with `error` for good. All such runs together hold up the healthy ones for 60 seconds at most, and
  then a WARNING names the one that is busy (with `at_once=1` they wait until its call returns). When it kills the process itself, it is set aside with one left, with any
  `pickup_limit` but None. After an outage of more than about 43 minutes a worker therefore finishes the open runs one
  after another. Before, a run that took hours held up all of them. A run that another worker picked up since the scan
  read its log is now one of them too, so workers that scan together no longer set a healthy run aside with the one
  that kills. The wait for a cut-off model call holds for an agent of an agent too. A run that a worker drives right
  now is no longer named as set aside; `set_aside` takes the lease of each run it lists for a moment. A scan over many
  waiting runs takes half the processor time.
- Nobody is asked any more what an agent run as a tool did when its run never began and the caller stops. The
  caller begins and ends that run at once, so a process that was only frozen cannot start it later: as `cancelled`
  at a cancel or a stop by a hook, and at its budget when that is spent, where the call waits for a raise. The
  run's first record has `share_usd` 0, and a run with that never acts, so a crash in the middle leaves nothing
  that a scan could drive. This holds when both agents share one journal. With two, a person is asked, as before,
  since a lost journal has no such run either.
- An agent spends nothing more once a run above it was cancelled, also when that cancel died before it reached the
  agent: a scan, or an `arun` of the agent alone, reads the logs of the runs above it before each step, and so does
  every agent below it, also one that a tool of your own starts with a pickled `ToolContext`. And an agent that was
  kept from beginning stays so when a person raises its own limits (`raise_limits=`): raise its caller's.
- A run that waits for an agent that a deploy changed: `deploy_check` lists it, also when the agent's run had ended at
  its budget. Other agents that it waits for go on. When none can, a scan tries it once and then only names it in a
  WARNING. Each scan left two more records in its log. While the changed agent's run is open, only a version with the old
  configuration can end it.
- A scan reads the journal that an `Agent.as_tool` agent has for itself: what that agent got done, and its unanswered
  requests, count for its caller. Three deploys no longer set such a caller aside while its agent gets further. A
  journal that does not answer such a read in 5 seconds is left out of that scan, with a WARNING.
- Workers with different budgets: when one whose budget is spent dies before the end of the run is stored, one without
  a budget goes on with the run and its agent. Its model no longer reads that the agent "ended with budget". And a
  run does not end at its budget while another process holds an agent that must be kept from acting: `arun` raises
  `RunBusyError`, and the next one tries again.
- Logs of the version before load and go on. An older meshloop can refuse a log that a scan of this one wrote
  (`LogError`, "run_picked_up counts 2 after 0"), so stop the old workers before you start new ones.

### Changed: long runs that compact, and runs that ended `context_full`

(Defaults taken 2026-12-27, owner to confirm; ADR 0011, points 4, 7, 9, 13 and 14.)

- A side effect that a summary took out of the conversation is not done again in ignorance. Before, a model that
  asked again for a refund it could no longer see made it again, under a new idempotency key. Now the first such
  call gets the earlier result and does not run; asked for once more, it runs. A call is the same unless it gives an
  argument another value: one left out, added, null or spelled out makes no difference. `tool_finished` has a new
  field for it, `repeats`, stored only when it is set (CTX-N4, CTX-R1). Runs without `compaction=` do not change.
  **A recorded run that did a hidden side effect again now replays as changed**, at that call: record such a case
  again (CTX-R6).
- What the model is told in the place of such a call says how the earlier one ended: done, failed half way, or cut
  off with what a person reported (CTX-R5). A long earlier result is cut to its two ends, so the next ask can run,
  and `loop_limit` replies in a row that only ask for what is held back end the run as a loop (CTX-R3).
- The list of side effects beside a summary also names those before the last 20, with their arguments, while it takes no
  more than half of a summary's room. Before, they were only counted (CTX-N4).
- A run that ended `context_full` can go on: `raise_limits=RunLimits(max_context_tokens=...)` is taken also when the
  run had no such limit, and with the same number when the agent now has `compaction=`. Before, both were refused,
  so a run whose server said "too long" was lost with all it had paid for (CTX-N5). The raise also gives the turn
  its tries for a summary back, so a run whose summaries were cut off or refused goes on with a larger
  `max_summary_tokens`, or once the server is put right (CTX-R2). A refused request is sent once more for an agent
  that compacts too, when no summary can be asked for (CTX-R4). `compaction_failed` has a new field, `request_hash`:
  the same raise sent twice does not pay twice for a summary that was no use. When one turn with many
  results fills the window, the turns before it are summarized and it is kept as it is.
- A run that compacts no longer ends because one tool result is longer than the window, or because its reasoning is
  signed and its server refused a request: the call for the summary shows the last results cut to their two ends
  (CTX-N5).
- A full run whose turns are small (about 100 to 1,000 tokens) goes on too. The call for a summary of all but the
  last turns did not fit, and no shorter one was tried, so `raise_limits=` with the model's window was a
  `ValueError` (CTX-R7). Now the most turns that fit are summarized.
- One reply that is no summary (empty, a tool call, cut off) no longer ends a run that is full: it asks again, at
  most 3 times for a turn, once with twice the room after a summary that was cut off, and in the first size again
  when the server refuses that much (CTX-R8). Each of these calls is paid for and counts in the budget. **A recorded
  run that ended `context_full` in one of these two ways now replays as changed**: record such a case again. The
  logs themselves load and go on as before, and no record has a new field.
- The first call after a summary is not warned of as a broken prompt cache, and is not in
  `RunResult.prefix_break_causes` (COST-N6).
- `Compaction(policy="rent_or_buy")` counts what a summary really costs an agent with an `output_type` or a forced
  tool choice: its call cannot read the prompt cache on Claude's API (COST-N7).
- `count_tokens` has 30 seconds, or `hook_timeout_s` when that is shorter. One that hung held the run and its lease;
  now the size is estimated, with a WARNING (CTX-N8).
- Behind a router, whose replies name another model than the one asked for, the size of a request comes from the
  last two counts and a margin of a quarter. Before, every byte was estimated, and a run stopped at about a third of
  `max_context_tokens` (CTX-N7).
- Tests: four tests of an eval's time limit gave a run 0.2 s of real time to reach the part that hangs, and failed on a
  busy machine. The part that hangs now moves the clock itself. Two tests of the agent no longer measure how busy the
  machine is either: one waits for its two calls to meet, and one counts processor time.

### Changed: traces after a kill, and money in a trace

- `meshloop.otel`: when a process takes a run over, it also sends the run span and the segments of the
  runs that the run's log names (`Agent.as_tool`), at any depth, each through its own agent's hook
  and settings. A child that had ended in the killed process kept loose spans before, although its
  parent went on: 71 of 150 random runs with a child agent, now none while the parent goes on (OB-X1).
  This holds too when the process that goes on was alive all the time and another worker ended the
  child and was killed. The first run waits for all of it together at most its own `timeout_s`.
- New: `await meshloop.otel.export_with_children(agents, run_id)` sends a stored run and every run its
  agents started, whole. README and ADR 0004 name the two moments to call it. It sends a run only as
  the agent that has the configuration the run started with, and refuses it otherwise: another
  agent's hook could record texts that the run's own agent keeps out. A child run whose agent has
  changed since is left out, with a warning (default taken 2026-12-27, owner to confirm).
  Two agents with one configuration that trace differently are refused: the log cannot say which it was.
- A call that was cut off and asked about, and whose agent's run then ended by itself, has one span and the
  event `meshloop.outcome.found`. It had two under one id, and a backend that keeps one lost part of the cost.
- New: `OpenTelemetryHooks(resend_calls=True)`, for a backend that keeps one span for each id: a
  takeover sends the model and tool calls of the past too, so a trace repairs itself without an export.
  Off by default (default taken 2026-12-27, owner to confirm; OB-X3).
- The span of a tool call says what the call spent (`meshloop.usage.cost_usd`), or that it could not
  say (`meshloop.tool.cost_unknown`). The backends' keys stay on the model calls, so what a backend
  shows is what those cost. The module, ADR 0004 and the proof claimed that it was the run's cost;
  with a paid tool it was not, and they now say so (OB-X2).
- The spans of a run that has ended account for its whole cost: the model spans' cost keys and the tool
  spans' `meshloop.usage.cost_usd` add up to `result.cost_usd` in an export (defaults taken 2026-12-29,
  owner to confirm). Before, a call to an agent that only reads had no span when the budget ended the
  run while it waited for more: its cost was on no tool span, and the agent's trace linked to nothing
  (OB-Y1). What stays reserved for a paid read that a crash cut off was on no span either, nor what it had
  reported when the run then ended (OB-Y2). New on tool spans: `meshloop.usage.reserved_usd`, a part of
  the cost, and `meshloop.tool.late_cost`, on a span of its own for what a call spends after its last one;
  the events `meshloop.outcome.*` no longer carry a cost. Each attempt of a paid read has its own span
  now, so the span of its result has the number of its attempt in its id, not always 1.
- A model call that was in the air when a run ended at a limit had two spans with one id after a raise,
  and a backend that keeps every copy counted its reservation twice. A tool's report that came in while a
  model call was in the air was also in that call's cost keys. Both are counted once.
- New on spans: `meshloop.prompt.break`, `meshloop.usage.by_model`, `meshloop.tool.verdict` (its note
  with `capture_content` only) and `meshloop.tool.partly_done`. A test fails for any field of an event
  that is neither in the trace nor listed with a reason (OB-X4).

### Changed: the random-kill suite

- `tests/chaos` kills a second agent too (`--family`): one that runs another agent as a tool,
  summarizes its old turns and has its limit raised. 2,000 random runs on JSON lines and SQLite and 300 on
  Postgres, killed 5,667 times, and every crash point on each: none went wrong (RT-7).
- The first agent was killed 2,470 times in 1,000 random runs on Postgres, up from 100 runs. None went
  wrong, so the 95% upper bound is 0.30% there too (RT-8).
- DESIGN.md says what the agent's own work costs per step and how it grows with the run: about 1 to 2 ms
  of CPU at turn 100, and 10 to 17 at turn 1,200 (RT-9).

### Changed: evals of an agent that runs other agents

- What the agents below a trial's agent spent is counted from their own logs, by the suite's budget
  and by the report, also when a budget stop, a timeout or SIGKILL cut the trial off inside one of
  them. Before, their cost was known only once the call had ended: five evals in a row with a budget
  of $0.30 each spent $1.50 and reported $0.0001 (EV-X1, ADR 0005).
- With `budget_usd`, an agent below that has no price, or a journal of its own, is a `ConfigError`
  before any model call. Pass `journal=setup.journal` to every agent (default taken 2026-12-27, owner
  to confirm).
- Two agents that ran side by side and both found the suite's budget spent crashed the whole eval
  with an exception group. The trial is now unfinished, as for one. The budget's overrun is at most
  one model call for each agent running, not for each trial.
- Once the suite's budget is spent, no model call is sent. The caller of an agent that had spent it
  made one more, and so did a run whose answer had to be corrected.
- A call in flight no longer counts as spent when an eval decides whether to go on. Its reservation is
  the most it could cost, often many times what it does, so trials and agents side by side stopped
  with most of the budget left. It still counts in the report, and for good once the call is cut off.
- A trial's record keeps the ids of runs that a tool started under an id of its own
  (`arun(run_id=..., parent=ctx)`), so they are counted after a crash or a budget stop too
  (`TrialRecord.named_runs`). An older meshloop refuses such a record.
- **A tool that runs an agent and reports its cost must name the run**
  (`ToolResult(..., cost_usd=..., child_run_id=...)`). Without the id the cost counts as a fee beside
  the run, so an eval counts it twice, and logs a WARNING that names the tool. Before, the run itself
  was not counted.
- `timeout_s` and a report's latency hold the time that an agent below used before a crash. A crash
  inside it gave the trial that time back, and could turn a timeout into a pass.
- An agent that spent its own budget by itself has failed, also when a call of an agent below was cut
  off that it was never charged for.
- `agent_key` covers the agents that an agent runs as tools. A changed model or prompt there was read
  as the same agent, and its old passes were served from the store. **A store of a suite whose agent
  runs others is refused: use a new one.** Keys of agents without any are what they were (EV-X2,
  default taken 2026-12-27, owner to confirm).
- A report's `models` has an entry for each agent (`agent`, `agent/helper`), and its tokens are those
  of all of them.
- A trial with a world starts over when an agent below had acted on the world and the process died.
  It went on with a new world that never saw the first action.
- An eval also closes the providers of the agents below.

### Changed: how far a run can pass its budget

Each choice here is a default taken 2026-12-27, owner to confirm (ADR 0001).

- Once the budget is spent, no call of a reply that still waits for its turn starts. Before, only the
  next reply looked at the budget: one reply that asked for 500 paid searches with $0.05 to spend ran
  all 500. Now the run goes over by the calls that were running at that moment, and those that never
  started run after a raise (HL-7).
- What a tool reports with `ctx.report_cost(usd)` is in the run's log before the call returns, and not
  only with the tool's result: a process killed later in that call lost it. In an async tool, write
  `await ctx.report_cost(usd)`; without the `await` it still works, and is stored a moment later. Each
  report of a sync tool now waits for one write of the log, for at most 5 seconds (COST-N2).
- `tool(max_cost_usd=0.05)`, new: the most one call can cost. The run counts that much as spent from
  before the call starts until it has ended, so a call that a crash or a timeout cut off counts for its
  most, and calls side by side pass the budget by one of them at most. A tool that spends more is
  logged as a WARNING. Without it, what a killed call had not reported yet is still lost (HL-8).
- Agents side by side (`as_tool`) get an equal share of what is left, and make no model call that could
  take them past it. Before, each of them could pass the budget by one call: eight of them spent $0.48
  of a $0.001 budget, and now $0.06. One that its share stopped goes on when the others are done, one
  at a time, in the same run (COST-N4). The agents that such an agent calls itself get parts of its
  share, under the same rule. What an agent that waits for a person has left of its share
  (`WaitingChild.holds_usd`) is given to no other, and no other call of that reply starts or goes on
  until it is done.
- A share has room for every attempt that the provider may make for one call: its `max_retries`, a new
  optional attribute of a provider (both built-in ones have it). A provider that retries and does not
  say so counts as one that does not.
- A reply that asks for agents and for tools with a `max_cost_usd` runs those tools first, and the
  agents share what is left. Before, each side had the whole budget: $2.05 spent of $1.00.
- A process that dies while agents run side by side leaves their shares as they were: the next one reads
  each agent's log before it gives anything out, and goes on with the open ones first. That holds too when
  a raise had reached an agent, or a person had gone on with one, before the process died again. It costs
  one read of the log of each agent of that reply, each time an `arun` takes a run up with such calls open: after a
  pause too, since the log does not say whether a process died.
- A cancel of a run that a crash had cut off also ends its agents that only read, and the run's cost holds what
  they had spent. Before, the run ended with a cost of $0.00 for them, and a scan went on with them and
  spent more.
- A run that ends after a crash also counts what the agents of its agents had spent, when the process died
  before the log of the agent in between said so. Before, its cost was too low until somebody raised its limit.
- A run counts an agent that only reads, and whose run had begun before a crash, also when a hook then blocks
  that call, and ends its run. The same holds for an agent that had answered when the budget then ends its caller.
  Before, that cost was in no log above it.
- Fixed: a model that asked an agent with side effects for the same task twice in one reply ended the
  run with a `ReplayError`, for good. The second call shares the run of the first, and now gets its
  answer. When the share of that run was too small, the two go on together; that ended the run with a
  `LogError`.
- Fixed: after a raise whose write had failed and was in the log all the same, or that another process wrote,
  nothing that a tool or an agent reported counted any more in that process: $0.60 was spent of a $0.10 budget,
  and the log said $0.02.
- The warning about a budget that cannot bound a model call (no price, or no `max_output_tokens`) also says that
  agents side by side can then each pass the budget by one call.
- The note of an `outcome_unknown` says that the run *was* stopping at its budget: a raise can have
  changed that since.
- A run whose agent was cut off a second time at a spent budget says `outcome_unknown` again, and names
  the run to go on with.
- New in the log: the event `run_resumed` (`meshloop.events.RunResumed`). An `arun` that goes on with a reply
  whose calls have not all ended writes it once, right before the first thing it stores. The log then says
  what each process did. An older meshloop refuses a log that holds one.
- `replay` no longer says that a run changed when its limits were raised after a crash, nor when its agents,
  paid calls, slow reads, approvals or side effects were anywhere in their work as its process died or a
  cancel came, nor when a call that waited for a free place never ran because another had spent the budget.
  It reads from the log (`run_resumed`) where each process ended. For a run that an earlier
  development version resumed after a crash, the log does not say it, so `replay` can still call it changed.
  So it can when a read without `max_cost_usd`, beside other calls, reports a cost that ends the budget
  and the process dies before that read ends,
  and now and then with `sequential_side_effects=False`, when calls were cut off side by side.
- `replay` no longer says that an agent changed which had only a share of its caller's budget, and went on in one
  `arun` with an agent of its own that had run short, nor a run that ended at its budget because of
  a cost that the `arun` before could not store.
- `replay` says that a run changed when a person had reported what a call did and today's agent has a result
  for it by then. Before, it raised the `ValueError` of a report that came too late.
- `replay` gives a paid read whose own server said "blocked" that answer back, and no longer takes it for a
  hook's word. It also no longer decides a call with an answer that a person gave only in a later `arun`.
- `replay` of a run that a crash had cut off, with an agent that has changed since, always ends: it says where the
  run goes no further. Before, it could go round for ever or raise a `LogError`.
- `replay` of a bare log notes a changed `max_cost_usd` of a tool that the run called, by what its calls had set
  aside. When other calls would run because of it, or because of a changed `max_parallel_tools` in a golden case,
  the run is called changed.
- `replay` of a run whose log leads nowhere for today's agent says that it lost its place there. Before, it said
  that the run ends with an error, or raised a `LogError` that called it a bug in meshloop.
- A paid read that does not fit in the budget beside the reads next to it still runs before a side effect that
  the reply asked for later. Before, the side effect could run first.
- An observer (`on_event`, `Hooks.on_event`) that raises on `run_resumed` does not keep a run from going on: the
  event that comes with it is stored first, and then the exception is raised.
- A budget is spent when the cost is within a rounding error of it. Ten calls of $0.01 add up to a
  little less than $0.10, and that rest bought an eleventh.
- A paid call that was cut off and has run again is logged as a WARNING when its tool names no
  `max_cost_usd`: what the first attempt had not reported is in no budget.
- An agent that its caller's budget stopped is no longer over: `raise_limits=` on the caller goes on
  with that same run. Before, the model read an error, asked again, and paid for the work again. Its
  runs are in `result.waiting_children` with the stop reason `budget`.
- A raise of the caller's budget also reaches an agent that waits for a person: it is written in that
  agent's own log. An agent's own `budget_usd` stays the most it can get.
- `raise_limits=` on the run of an agent that ended is refused (`ValueError`) when its caller has read
  how it ended: raise the caller's instead. Before, that run went on behind its caller's back.
- `arun(run_id=..., parent=ctx)` on a run that has ended goes on with it when `ctx` has more budget
  for it than it had. In every other case it returns the result, as before.
- `memory_add` counts what the backend spent on the model calls of a write: `Episode.cost_usd` and
  `MemoryBackendError.cost_usd` (0 by default; None says that nobody knows). `GraphitiMemory(price=...)`
  works it out from the tokens that Graphiti counts. **Without `price=` it is unknown, so a run with a
  budget ends with `error` after its first save.** The cost of embeddings, of a reranker and of a
  search is not counted. `memory_tools(add_max_cost_usd=...)` is `max_cost_usd` for a save (COST-N3).
- `RunResult.cost_by_model` holds the calls that wrote a summary too, so its sum is the cost of the
  run's model replies. What tools spent and lost attempts are in no part of it (COST-N5).
- Tool costs that add up to more than a float can hold make the cost unknown; it was infinite.
- `max_turns`, `max_tool_calls` and `loop_limit` do not reach the agents a run calls: each has its own.
  README-meshloop.md and DESIGN.md now say so, and why (HL-9).
- New in the log: the event `tool_reserved`, `tool_started.reserved_usd`, `run_started.share_usd`,
  `limits_raised.by_parent` and `share_usd`, and `holds_usd` of an agent in `children_waiting`,
  which may give the reason `budget`. The new fields are written only when they are used, and older
  logs load and fold as they did. An older meshloop refuses a log that holds one of them.

### Changed: a failed side effect

- A side effect that fails is an ordinary error only when its failure proves that nothing was done.
  Everything else is `outcome_unknown`: an idempotent call runs again under its key, and any other
  waits for a person. New among the unknown ones: an HTTP 5xx, 3xx, 408, 409, 423, 425 and 499;
  dropped connections and timeouts of urllib, requests, aiohttp, smtplib and `subprocess`; and an
  exception of the tool's own that proves nothing. Before, each was handed to the model, which did
  the action again under a new key: a 502 from a payment API was a second charge (RT-1; default
  taken 2026-12-27, owner to confirm). **Runs may pause where they went on before.** A tool that
  knows that nothing was done raises the new `meshloop.tools.NothingDone`.
- A second attempt that fails no longer settles the call: it may not have connected, while the first
  one went through. `ToolFailure(..., final=True)` speaks for every attempt.
- MCP: an `isError` result, an internal error, or any error that does not say that the request was
  refused is unknown for a tool with side effects (T-17). `ToolPolicy(errors_are_final=True)` keeps
  the old reading for a tool. An HTTP 408, 409, 423, 425 or 499 now counts as sent. A server that
  asks for more input (`input_required`) may have done a first step, so that is unknown too.
- Five things that look like proof that nothing was done are not read as one: any failure after a
  redirect, by httpx, urllib3 and `guarded_client` too; a failure of a request that urllib3 had
  already sent once by itself, as it does with a PUT or DELETE; an exception group; and a file error
  out of a helper or a library. Each led to a second charge. A host that refuses the connection at each
  of its addresses is still a proof.
- **A refusal counts only for the step it came from** (T-22). A tool that charged a card and then got a 404
  from another service failed with an ordinary error, and the model charged again. See `acts_last` above.
- A connect or pool timeout of an async client (`httpx.AsyncClient`, aiohttp) is unknown: a tool
  that posts again in its `except TimeoutError` may raise an error that no longer shows the first
  request. With a sync client it is still a proof that nothing was sent.
- The pause's note says how the call failed, so the person who checks knows what to look for.

### Added

- `python -m meshloop.evals replay` and `meshloop.evals.replay()` take a run that waited for an agent
  it runs as a tool; it was refused. The agent behind the tool is not run: the result says so and
  lists its runs, which replay by themselves. A golden case notes when that agent changed; a case recorded before
  today has nothing to compare, and a new one of such an agent is refused by an older meshloop
  (EV-X3, EV-X2).
- A replay takes a run whose limits were raised twice in a row, for example while it waited for an
  agent. It called the same agent a changed one.
- A comparison of two reports names a case that fell further than luck often takes one, and that
  fails nothing: "look again", with the number of trials that would settle it (`Comparison.suspects`,
  `meshloop.evals.Suspect`). The verdict stays what it was. In a suite of 40 cases at 5 trials, one
  case that falls from 100% to 40% is now caught or named in 2 runs of 3; the gate alone catches it in
  1 of 3 (EV-N3, default taken 2026-12-27, owner to confirm).
- `Price(tiers=...)`, for a model that charges more for longer prompts, such as Claude Haiku 5.5
  above 100,000 prompt tokens. A call's cost and its reservation both use the rates of the prompt's
  size, so a budget holds past the step; with one flat price, a run could spend five times what it
  counted. A price without tiers works as before. When a known step is missing from `prices=`, or one of
  its rates is too low (a cache rate too), an agent with a budget says so when it is made, for the
  models its calls may reach. `PriceTier` is imported from `meshloop.types` (C-5, ADR 0001).
- `RunResult.cache_hit_rate`: the share of the run's prompt tokens read from the provider's cache
  (C-1).
- `RunResult.prefix_break_causes`: for each call that `prefix_breaks` counts, whether the system
  prompt, the tools, the settings or the history changed. Each break is also logged as a warning
  with the number of the call, except the one a forced `tool_choice` always makes (C-12).
- `RunResult.cost_by_model`: what each model used and cost. After a reply that several models served
  (server-side fallbacks), only the sum was kept (C-11).
- `model_responded` records two new fields, `prefix_break` and `cost_by_model`. Older logs load and
  fold as they did. The other way round does not work: every reply is recorded with them from now
  on, so an older meshloop refuses the log. Do not roll back over open runs (ADR 0001).
- `examples/budget_across_runs.py`: an allowance per user and day over many runs, and one answer for
  a question asked twice. ADR 0001 says why a budget across runs, a price table and a semantic cache
  are not part of meshloop, and what to do instead (C-10).
- `benchmarks/anthropic_cache_check.py` compares prompt layouts too: for each, whether the cache is
  read and what it saves. One run answers it all and cannot cost more than $0.05. The numbers wait for
  a paid run: only its dry run and its tests have been run (C-3).
- A person's no can say why. `approvals={"c1": Deny("the most is 100 USD", retry=True,
  by="ana@example.com")}`, or `approve()` returning one, stores the reason, the wish for a changed
  call and who decided in `approval_decided`, and the model reads the reason as the call's result.
  `Approve(by=...)` says who said yes. `True` and `False` work as before, and `by` is never sent
  to the model or put in a trace. `Approve` and `Deny` are imported from `meshloop.types` (HL-2).
- Every pause for a person is one record, `run_paused` (`meshloop.events.RunPaused`), which names
  the calls that wait and what for. A second pause of the same turn, after one of two calls was
  decided, had no record, so nothing in the log said that the run was waiting again (O-5, HN7).
  Older logs fold as they did. `meshloop.otel` ends a segment there: the wait for the second
  answer is in no segment, and the span of a pause no longer waits for the resume to be sent.
- `StopRun("the refund desk is closed")`, returned by a `before_tool` hook or by a tool, ends the
  run with that reason: no later call starts, a call that is running ends first, and one that was
  cut off is still put to a person. The run ends `cancelled`, or `budget` or `error` with
  `StopRun(..., stop_reason=...)`. Imported from `meshloop.types`. One that a generator yields or
  returns, or that is inside a list, a dict, a dataclass or a pydantic model, counts as well. A
  generator that yielded it keeps its stop when its cleanup then raises, yields again or hangs past
  the deadline: the call was reported as failed, and the next side effect ran.
- `Agent(max_tool_calls=...)`: the most tool calls a run may ask for. A reply that passes it ends
  the run with the new stop reason `max_tool_calls`, and none of its calls runs. Recorded with the
  run's other limits, so a resume can tighten it and not loosen it. Off by default (HL-4).
- `arun(run_id=..., raise_limits=RunLimits(budget_usd=2.0))`: a run that ended at its budget,
  `max_turns`, `max_context_tokens` or `max_tool_calls` goes on when the caller raises that limit.
  The raise is in the log (`limits_raised`), nothing the run did is done again, and each call
  keeps its idempotency key. Without `raise_limits=` a resume still never loosens a limit. A raise
  that would lower a limit, or leave the run to stop again at once, is refused and nothing is
  written (CTX-N1).
- `Agent(output_type=..., output_retries=1)`: an answer that does not match goes back to the model
  with what is wrong with it (`answer_rejected`). Each try is a model call that counts for the
  budget and `max_turns`. The message quotes nothing of the answer: a key the schema does not
  declare is not named, and the message of a validator of your own is not sent (put the rule in the
  field's `description`). Off by default (HL-5).
- `Agent(hook_timeout_s=...)`, `Agent(max_parallel_tools=...)`: see "Changed".
- DESIGN.md and README-meshloop.md have a "Non-goals" section: what the loop does not do, why, and
  what to do instead, with a test for each way round that leans on the loop (HL-6).
- `Agent(compaction=Compaction(...))`: a run near `max_context_tokens` asks the model for a summary of its
  old turns and goes on with it, instead of ending `context_full`. Only the prompt gets shorter: the log and
  `result.messages` keep every turn, and `result.compactions` holds the summaries. The task stays word for
  word, and the side effects already done are listed from the log. The summary call is reserved, counted in
  the budget and traced; a resume sends the same bytes; a crash pays for one summary more at most. Works
  with every provider; off by default (L-C12, CTX-3; [ADR 0011](adr/0011-compaction.md)). New events:
  `compaction_requested`, `context_compacted`, `compaction_failed`, imported from `meshloop.events`. An
  older meshloop refuses a log that holds one.
- A run that compacts may read the same thing again after each summary without ending `loop_detected`: the loop
  check counts a repeat only when the earlier result was still in the prompt. A side effect that was started is
  counted over the whole run, since the summary's list of actions keeps it in the prompt: the same payment once
  in each window ends `loop_detected`, as it does without compaction. Without compaction nothing changes.
- Summaries that keep failing are bounded over the whole run: after 3 turns in a row that used up their tries
  (errors, crashes and unusable replies alike) the run asks for one only when it would end otherwise. An
  unusable reply is stored with its tokens and cost (`compaction_failed.replied`).
- `benchmarks/long_run.py`: a scripted job 12 windows long, killed 100 times, that finishes and pays each of
  its 400 orders once. Free, no network. It proves the mechanism, not the quality of a real model's
  summaries. The committed result is in `benchmarks/results/`.
- `CountingProvider` (`meshloop.providers`): a provider that can count a request's tokens before it is sent.
  `AnthropicProvider.count_tokens` uses the API's free endpoint; `OpenAICompatible(token_counter=)` takes a
  function of yours. The context limit asks it when a request's bytes alone would not fit (CTX-12).
- `ProviderError(too_long=True)`, stored as `model_failed.too_long`: the server says that a request does not
  fit the model.
- `meshloop.otel`: a summary call is a `chat` span with `meshloop.compaction` and
  `meshloop.compaction.through_turn`.
- `meshloop.otel`: every span's id comes from the run's log. So whatever a killed process had sent,
  the process that goes on with the run sends the run span and every segment again under the same
  ids, and no span is left without its parent; and `export_run` of the log sends the calls that were
  lost without doubling the ones that arrived, in a backend that keeps one span for each id. A
  segment is never split: `meshloop.run.continued` is gone, and a segment sent before it ended is
  marked `meshloop.run.in_progress` until the whole one follows. A resume by another process now
  sends the run span and the past segments after a clean pause too: equal copies, with none of the
  keys backends read cost from. What a backend does with two copies was not tested (OB-N1, N3;
  ADR 0004).
- `meshloop.otel`: a run that another run's tool call started has a span link to that call, and
  names it (`meshloop.run.parent_id`, `meshloop.run.parent_call_id`); the call's span names the run
  (`meshloop.tool.child_run_id`). `export_run(log, parent=parent_log)` gives an export the link
  (OB-N2; ADR 0004).
- `OpenTelemetryHooks(timeout_s=5.0)`: an exporter or a span processor that hangs inside the hook
  holds a run that long once, and so does a journal; an exporter that gives up and hangs again costs
  the run a hundredth of that each time. The hook makes its spans on a thread of its own, so a
  synchronous exporter no longer blocks the event loop either. It reads a `JsonlJournal`, a
  `SqliteJournal` or a `MemoryJournal` on a thread that nobody waits for, so a disk that does not
  answer the hook holds up neither `agent.run` nor `asyncio.run`. This costs more per record than
  before: ADR 0004 has the numbers (OB-N3).
- `OpenTelemetryHooks.close()` reads the log of each run it has open, and so does a hook that lets go
  of a run past `max_runs`. A process that lost its run while it lived used to send its short copy of
  a segment after the whole one, and a backend that keeps the last copy then showed a finished run as
  unfinished. `await hook.aclose()` is new: `close()` for a journal that is read on an event loop,
  such as `PostgresJournal` (ADR 0004).
- `meshloop.otel`: `meshloop.approval.decided` says when the person asked for a changed call, and,
  with `capture_content=True` only, who decided and what they wrote, for logs that record it. ADR
  0004 declares what a trace leaves out: the time to the first token, the provider's id for a reply,
  and the caller's trace (O-5, O-9).
- `README-meshloop.md` has a section on tracing, whose examples a test runs against a local collector
  (O-7). `tests/sdk/test_otel_otlp.py` sends real OTLP requests for a normal, a paused and a killed
  run, decodes them and checks what a backend would see; `examples/otel_backend_check.py` plays the
  same runs for a person to look at once in a real backend, which nobody has done yet (N4).
- `recovery.scan` survives a run that kills its process (a tool that crashes the interpreter, or
  uses all the memory). Before, every scan died in that run and the runs after it were never
  finished. A scan now writes each pickup to the run's log (the new event `run_picked_up`), drives
  the runs that may be to blame last and one at a time, and sets a run aside after 3 pickups in a
  row with nothing done. A pickup counts only when the process died: when the run raises or the scan
  is cancelled, the scan takes it back, so an outage of a service that a hook needs sets no run
  aside. `recovery.set_aside(journal)` lists those runs, `recovery.try_again(journal, run_id)` puts
  one back, and `scan(..., pickup_limit=)` changes the limit (RT-3; the 3 is a default taken
  2026-12-27, owner to confirm).
- `tool(verify=...)`, and `Toolbox(verifiers={name: ...})` for a tool somebody else made: a check
  that asks the outside system what a side effect did. It runs after each call and, for a call that
  was cut off, before a person is asked. Its verdict is stored with the result
  (`tool_finished.verdict`, `verdict_note`, `verified`; the same three on `tool_output_stored`), so
  a resume does not ask again. It is never asked while the call's first attempt still runs in this
  process (a sync tool past its timeout), and its words go through the `on_tool_result` hooks before
  they are stored. When a tool says that it succeeded and its check says that nothing happened, a
  person is asked. The new error kind `did_not_happen` is a cut-off call that the check ruled out
  (RT-4, L-C4). Without `verify=` nothing changes. In an eval store, an agent's key says which of
  its tools have a check (ADR 0005).
- `meshloop.otel`: a call whose result came from its check has the span event
  `meshloop.outcome.verified` (ADR 0004).
- Older logs load and fold as they did. An older meshloop refuses a log that holds `run_picked_up` or
  a verdict, so do not roll back over open runs.
- `examples/worker.py`: a whole worker process to copy. It takes new work, scans when it starts and
  every minute beside that work, names the runs that need a person, and on SIGTERM finishes what it
  has. A task is removed only after its answer is stored, and a damaged log stops no other task.
  Tested with a real SIGKILL and SIGTERM.
- DESIGN.md, "Deleting old runs": what is safe to delete, and a tested recipe for each journal.
- `tests/chaos/ablation.py`: the crash points again, with one protection switched off at a time. The
  table in DESIGN.md, "What each protection is for", shows what goes wrong without each (RT-6). The
  harness has three new options: `--checks`, `--rivals` (two processes on one run) and `--scans`.
- `Agent.as_tool(name, description)`: an agent as a tool of another one. Each call is one run of
  that agent, whose id is the call's idempotency key, so a pause, an outage, a crash or a poll never
  starts a second one. A child that waits (an approval, an unknown outcome, its provider) pauses the
  parent with the same stop reason, and `RunResult.waiting_children` names it. One that ends without
  an answer is an error that says what it had done; if it had changed the outside world, the next
  call of that tool waits for a person. While the child's run is open, a person's report about the
  call is refused, and the error names the run to continue or cancel. It replaces the hand-written
  pattern README used to show: there, a paused child read as `null`, and the model asked again and
  paid twice. Defaults taken 2026-12-27, owner to confirm (DESIGN.md, "Agents that call agents").
- `arun(parent=ctx)`: the run a tool of your own starts names its parent (`run_started.parent_run_id`,
  `parent_call_id`), gets the smaller of its own budget and what the parent has left, and treats the
  task as outside text when the parent's model had read any.
- A tool can report what it spent: `meshloop.tools.ToolResult(output, cost_usd=...)`, or
  `ToolContext.report_cost(usd)`, which counts even if the call then fails or times out, and also
  what a sync tool's thread spends after that, or a hook. It is in `RunResult.cost_usd` and in the
  budget, and `ToolContext.budget_left_usd` shows what is left. Runs with a budget whose tools report
  costs therefore stop sooner (C-9, HL-1). An amount that comes after the run has ended is logged as
  a WARNING.
- A tool's cost is kept until the log holds it. A write that fails or is cancelled used to take the
  amount with it, and the run went past its budget: now the next `arun` in the process writes it,
  once, also if the failed write had landed. A tool that never stops reporting no longer holds up
  the run. What is reported on `dataclasses.replace(ctx, ...)` counts, as on the context itself. A
  process made by `os.fork()` gets a new lock for this, so a report there cannot hang; it reaches no
  run, and is logged.
- One failed write of a child run's first record is no question for a person any more: the next `arun`
  of the parent starts the child, which had done nothing yet.
- The taint gate reads an input with many marked parts in one long word once. 2,000 parts held the
  event loop up for seconds.
- `meshloop.guard.Outside`: marks a run's input, or a part of it, as text from outside, so the taint
  gate asks before a side effect uses a value from it: `arun(["Answer:\n", Outside(email, "email")])`.
  A value split over two parts is found as well. `MemoryContext.arun` takes it too, and the facts it
  recalls keep the source `"memory"` in a run that another agent started (SEC-18).
- `meshloop.recovery`: `scan` continues a run that waited for another agent's run once that one no
  longer waits, and `deploy_check` finds the agents behind `as_tool` by itself.
- `meshloop.evals`: what an agent run as a tool costs is counted once in a report and in the suite's
  budget, and an outage or an unknown outcome inside it is an error of the trial, never a failure.
- New in the log: the events `tool_spent` and `children_waiting`, and fields on `run_started`,
  `tool_finished` and `tool_output_stored` (DESIGN.md, "Schema policy"). Older logs load and fold as
  they did. An older meshloop refuses the logs of runs started from now on: do not roll back over
  open runs.
- `key_valid_s=` on `@tool`, `Tool` and `ToolPolicy`: how long a receiver remembers an idempotency
  key, 24 hours by default. A call cut off longer ago is not run again; the run asks a person (RT-2;
  default taken 2026-12-27, owner to confirm). Set `None` where the key is kept for ever, and for a
  tool that runs another agent with `run_id=ctx.idempotency_key`. `memory_add` and
  `Agent.as_tool` do. A tool's check (`verify=`) is asked before the person is.
- A run goes on when only its MCP server changed while it waited. Tools that are the same are
  called; one that changed or is gone is refused with a result that says so, an approved call too; a
  new one is not offered. Before, the run ended in `ReplayError` and nobody could finish it.
  An agent without the server, or one that leaves out or renames a tool that the server still
  offers, is refused as before, and `scan` picks the agent with exactly the run's configuration
  first. `run_started.outside_tools` holds the definitions, so an older meshloop refuses the log of
  a run started from now on: do not roll back over open runs. Older logs load and behave as before.
- MCP: a WARNING when a tool's definition changed and the server did not announce it, with pins or
  without (T-20). The pin's promise is now worded as what it is: about a change the client has seen.
- `Toolbox.refusal(call)`, and a person is no longer asked to approve a call whose arguments do not
  fit the tool: the model gets the error at once (T-21).
- MCP: the credentials you give a server are masked in successful results as well, before they are
  stored, sent to the model or exported, and in descriptions, schemas and instructions (T-18). So is
  a part of one that the server quotes alone, such as one cookie or the secret of `user:secret`.
  Ordinary words in such a header (`username=`, `algorithm=`, a cookie `env=production`) are masked
  in errors only, so results keep their fields.
- A provider's strict mode for tools is a declared non-goal, with the reason (T-13; DESIGN.md, ADR
  0002).
- `meshloop.evals`: a recorded run can be replayed, for free, on the agent of today. `replay(agent,
  "run-42")` takes the model's replies, the tools' results and the people's answers from the run's
  log, in any journal; no model is called and no tool runs. It says which part of the request
  changed, at which byte and in which model calls, and the first step that the loop now decides
  differently. A golden case (`Golden.record`, `save`, `load`, `replay`) keeps the requests too, and
  the agent's other settings, so it also names the tool or the setting that changed: side effects
  that no longer take turns, a shorter `max_output_chars`, a price that would now stop the run at
  its budget. What it prints is searched for secrets. From a shell: `python -m meshloop.evals
  replay` and `golden`. It cannot show how a real model reacts to a change, and says so
  (E3, L-E3; ADR 0005).
- A run can no longer get stuck when the model asked an agent for the same thing twice in one reply
  and that agent's log is gone: once a person said what the first call did, every later `arun`
  raised `LogError`. The second call is now answered as a copy of the first (found by replaying
  random runs; E3).
- `evals/golden.py`: CI replays seven recorded runs of the shop's agent, and fails when one comes
  out differently or when one of four planted changes is not caught. `python -m evals.golden
  record` makes such cases from a real model (E3).
- `FakeLLM.from_records(records)`: a scripted model with the replies of a stored run (E3).
- `Report.compare` prints what a mean trial costs, in dollars, tokens and time, next to the pass
  rates, and the cases whose cost rose most. `max_cost_rise=0.2` (`--max-cost-rise 0.2`) fails the
  gate when the cost rose by more than that part, or is unknown. Before, an agent that cost fifty
  times as much compared as "OK" (EV-N1; ADR 0005).
- A new or changed eval case that passes no trial fails the gate until `accept_failing=`
  (`--accept-failing FILE`) names it. `accept=` still accepts a change, and no longer hides that the
  case now passes nothing. A comparison shows how each new and changed case did, and names the cases
  that have never passed. **A gate that was green with such a case turns red** (EV-N2; ADR 0005).
- An eval report names the model, the settings and the dates of the agent and of each judge
  (`Report.models`), and a comparison warns when a judge's snapshot moved or a judge runs on the
  model it judges. A meshloop from before this refuses reports and trial stores written from now
  on; older ones are read as before (E6; ADR 0005).
- `meshloop.evals.calibration`: a judge against a person's labels. `label-sheet` writes the trials
  for a person to grade, without the judge's verdict, and `calibrate` prints the agreement, Cohen's
  kappa and the false-pass rate, each with its interval. It refuses too few labels, and labels of
  other answers than the report's: each row of the sheet carries a key of the answer it shows (E6;
  ADR 0005).
- `python -m meshloop.evals` exits with 2, not 1, when the code it loads or the command itself
  raises: 1 means that something changed or dropped (E3).
- README: an Evals section to follow in five minutes without a key, run line by line by a test (E7).
- `meshloop.otel`: the backends' cost keys, `gen_ai.usage.cost` and `operation.cost`, are on the
  `chat` spans (the generations) and no longer on the segments. Each is what that call cost the
  run, the reservations of its lost attempts included, so they add up to `RunResult.cost_usd` and
  nothing is counted twice (N4; ADR 0004).
- Tests: `tests/conformance/test_trace_completeness.py` plays every conformance case on every
  journal and checks, live and exported, that each model call, tool call, pause and stop in the
  log has exactly one span, and that each model call carries the cost the log gives it. It
  prints the totals, and PROOFS.md has the count (L-B4).
- `benchmarks/otel_overhead.py`: what the live hook adds to a run, with its spread and a control
  arm. The committed result is in `benchmarks/results/`, and ADR 0004 shows it (L-B5).
- ADR 0004 has a version policy for the names of spans' attributes and events, and a test that
  fails when one is added, renamed or dropped without a decision (O-8).
- `Agent(max_context_tokens=...)`: a run stops with the new stop reason `context_full` before it
  sends a request that could hold more tokens than that, instead of ending in the provider's 400.
  The limit is recorded with the run's others (`run_started.limits`), so a resume can tighten it and
  never loosen it. Off by default (L-C10, ADR 0009).
- A reply that Claude ends with `model_context_window_exceeded` has the finish_reason
  `context_window`, and its run ends `context_full` with an error that says the window is full. It
  read as `max_tokens`, "cut off by the output-token limit", whose usual remedy makes it worse
  (CTX-5). Code that looks for `max_tokens` after such a reply must look for `context_full`.
- `Agent(offload_over_chars=...)`: a long tool result is kept whole in the log (the new event
  `tool_output_stored`, up to 1,000,000 characters), the model reads a preview of it, and the
  built-in read-only tool `read_result` pages the rest back. A crash between the stored output and
  the call's result never runs the tool again. Off by default (L-C11, ADR 0009).
  `ToolOutputStored` is imported from `meshloop.events`.
- Older logs load and fold as they did. The other way round does not work: every run started from
  now on records two new fields (`limits.max_context_tokens`, `reset_tool_choice`), so an older
  meshloop refuses its log. Do not roll back over open runs (ADR 0009).
- Side effects of one reply run one at a time, in the order the model asked, and none starts after
  one whose outcome is unknown; read-only calls next to each other still run together. Before, a
  refund could overlap the charge it undoes. A cancel while one runs keeps the next from starting,
  and one that comes while `before_tool` hooks are asked, or while a cut-off call waits to be tried
  again, keeps the first from starting. `Agent(sequential_side_effects=False)` runs every call of a
  reply at once, as before (HN5, ADR 0009). A reply with several slow side effects takes longer by
  default.
- A forced tool choice (`"required"` or a named tool) becomes `"auto"` once a reply has called a
  tool. Before, it was sent on every call, so the model could never answer and the run went on to
  `max_turns`. `run_started` records it as `reset_tool_choice` (absent in older logs, which keep
  their old behaviour), and `Agent(reset_tool_choice=False)` keeps forcing (HN6, ADR 0009). It
  costs one prefix-cache break, counted in `prefix_breaks`.
- A model call's reservation covers every model that may bill it. With server-side fallbacks on
  (`AnthropicProvider(fallbacks=...)`), it adds the worst case of each fallback to the main
  model's, at its own price, since the API bills a model that declines part way and the one that
  takes over; a lost attempt is charged the same. Before, only the main model was priced, and one
  call with a dearer fallback could spend five times the budget (C-7). A fallback with no price
  makes the reservation unknown, and the Agent warns. Budgets with fallbacks on therefore reach
  `budget` sooner after a lost attempt. The Agent now reads an attribute named `fallbacks` from
  any provider, once, when it is made: a list of model names or `"default"`. Any list
  of strings is read as model names, so rename the attribute if yours means something else by it;
  a value of any other shape is not used, and an Agent with prices warns.
- A reservation starts from the provider's own token count of the last request when the new one
  only adds to it, instead of counting the whole conversation at one token per byte, so a lost call
  is charged much closer to its real price (L-C16). Only the added messages are rendered for it,
  so a long conversation is still rendered once per call.
- Copies of a side effect in one reply are matched on their parsed, validated arguments too, not
  only on their text, so `10`, `10.0` and a parameter's default spelled out are one call: copies
  of an idempotent call share the first copy's key (they got one key per spelling, and the card
  was charged once each), and copies of any other side effect wait for a person. Calls with the
  same text are always copies, whatever they parse to. `True` is never `1`, and inside a pydantic
  model a field left out is not the same as one sent with its default. A call that already started
  keeps the key in its log (N7).
- `meshloop.secrets`: a `SecretRegistry` for the app's secrets. Register each once
  (`secrets.add("stripe", value)`), read it in a tool with `secrets.get("stripe").reveal()`, and
  meshloop masks it from then on, in its usual encodings too: in every tool's result and
  error, in a model provider's error, in what a verifier says and in every line meshloop logs; in
  other libraries' log lines, with `SecretLogFilter` on your handlers. (`RedactSecrets()` in `hooks=`
  does the same for results that a toolbox of your own returns.) What you or the model write (prompts, arguments, replies) is not masked, and a
  tool that means to leak still can: the module's docstring lists the limits (L-S4; ADR 0010, I).
- `meshloop.guard`: `TaintGate` says, from the run's log alone, whether a side effect's argument was
  copied from outside text (a web page, an email, a recalled memory), and names the text it came
  from; `mode="run"` asks about every side effect once the run has read such text. `mark` puts
  outside text between tags it cannot close. A trusted tool that only repeats the address it was asked
  about does not make that address trusted.
- `Agent(guard=TaintGate(...))`: a call the gate asks about waits for a person, as one of a tool marked
  `requires_approval` does, and outside text reaches the model between marks. The gate's settings are part
  of the fingerprint. Without a guard nothing changes (L-C14, L-C15; ADR 0010, J and K).
- The taint gate stays on when an MCP server changes or removes its own tool while a run waits for a
  person. Before, the old description, which the model still read, stopped counting as outside text,
  and the order in it was carried out (SEC-23). `gate.explain` reads the description from the log. Of
  two clients with one name, a trusted one does not vouch for the other. The error of a resume whose
  server offers no tool today says so.
- A task that an agent with an untrusted MCP server hands to another agent counts as outside text there
  (SEC-24), and the summary of a run whose input held a marked part is marked too (SEC-25).
- Run mode asks about a read-only tool that takes a URL, unless `sinks=` names it: a URL can carry data
  to any address (SEC-21; default taken 2026-12-27, owner to confirm). It knows one by the name or the
  format of an argument, also inside a model, optional or in camelCase, or by a URL in the call.
  `sinks={"fetch_page": []}` lets it run.
- The gate knows a tool that a stranger described by `Tool.outside`, whose new field `trusted` says
  whether the application vouches for it. It no longer looks for a `client` with a `trusted` setting,
  so a tool class of your own that relied on that sets `self.outside = Outside(...)`.
- `MCPClient(check_pins_each_call=True)`: list the tools again right before each call of a pinned tool,
  so that a change the server kept quiet about is seen in time, for one more request per call (T-20).
- The `security` workflow says on its own page when there was no lock to check, and its weekly run
  fails until `.github/ci-lock.txt` is committed; the sandbox job writes down which image and Docker
  version held (SEC-9, SEC-5).
- `tests/injection/`: 78 scripted attacks and 29 honest tasks, played against no gate, value mode and
  run mode. Value mode stops 67 of the attacks and holds up 9 of the tasks, run mode 76 and 26
  (on the first 66 and 27, before this round's changes: 20 and 3, 57 and 20). A test fails when the
  committed table is not what the gate does. It measures the gate, not a model (SEC-8, L-B9; ADR 0010, J).
- An agent whose tools read outside text and act without asking, and that has no gate, logs one
  warning from `meshloop.guard`. With a gate, a read-only tool with a URL argument that `sinks=` does
  not name gets one, and so does an MCP tool whose description holds characters that do not show.
  `sinks={"fetch_page": []}` says that there is nothing to check, and silences it (SEC-21).
- The README has a Security section with a starting setup: secrets, a guarded client, the taint gate,
  and what each mode stops (SEC-21).
- `meshloop.guard.visible(text)`: a call's arguments with the characters that do not show written as
  their codes, for the person who approves. A `Taint` shows its values the same way (SEC-19).
- MCP: a request that the egress policy refused is an `MCPConnectionError` with `sent=False`, so a tool
  call it stops is an ordinary error and nobody has to check what it did.
- `meshloop.net.guarded_transport(policy)`: the egress guard for a library that makes its own
  `httpx.AsyncClient`: `StreamableHTTP(url, transport=guarded_transport(policy))` keeps an MCP client,
  its sign-in included, on the hosts you list (SEC-6; ADR 0010, F).
- The `security` workflow: a dependency audit that fails on a known vulnerability, an install from a
  lock with hashes once `.github/ci-lock.txt` is there (`scripts/ci_lock.py` prints it), and the
  sandbox's escape tests in real containers. On each push and once a week (SEC-9, SEC-5, L-R7).
- `meshloop.sandbox`: `sandbox_tool(DockerSandbox("python:3.13-slim@sha256:<digest>"))` is a tool
  that runs the code the model writes in a new Docker container: no network, a read-only root, no
  capabilities, no new privileges, not root, and limits on memory, processes, CPU, time and output.
  The container is removed on a normal end, a timeout and a cancel. When Docker's daemon cannot be
  reached, the call fails at once, and a WARNING names the container in case Docker had just made it.
  Opt-in; the image is yours, and is never pulled at run time (L-S3; ADR 0010, L).
- `meshloop.recovery` (L-J5, G5). `scan(journal, agents)` continues every run that a crash or an
  outage left in the middle, each once and under its lease, by the agent whose fingerprint its log
  stores; a run that waits for a person, or that another worker drives, is left alone, and one run
  that fails is logged and stops no other. While a provider is down, scans leave a run alone for
  1, 6, 36 and then 216 minutes (`outage_wait=60`, in seconds), so that a scan every minute does
  not use up the 5 requests of a turn and end every open run (default taken 2026-12-26, owner to
  confirm). A child run that a tool drives on the same journal with `run_id=ctx.idempotency_key` is
  left to that tool, a plain `@tool` too, which takes its answer, until the call has a result or a
  person is asked what it did; for one with another id, do not pass its agent, or use `where=`. The
  parent waits for a later scan while a dead worker's lease on the child still runs, or while its
  own log or the child's cannot be read. A parent that would only ask a person what the call did
  pauses at once. The `meshloop.recovery` logger names each run that is left to its parent, to
  another worker or to the end of an outage (INFO), and each one that could not be continued
  (WARNING). `deploy_check(journal, agents)` lists the open runs that a release's agents could not
  continue. Every journal has `unfinished(limit, paused=...)`, the ids of the runs that have not
  ended. `examples/recovery.py` kills a worker and shows all three.
- `meshloop.journal.read_after(journal, run_id, after_seq)`: the records a consumer of `on_event`
  has missed (L-J2). `SqliteJournal` and `PostgresJournal` read only those, through a new
  `load_after`. `meshloop.journal.check_append` is the write rule every journal keeps, public now,
  for a journal of your own, and `meshloop.journal_kit.check_journal` runs every rule against one.
- Each record of a `SqliteJournal` has a checksum, as each line of a `JsonlJournal` has: a flipped
  bit in the file gives the log as it was, a clean prefix or a `LogError`, never a changed log
  (L-J1a). Before, about 1 load in 20 after one flipped bit gave a record with another text or
  time, and some raised a `UnicodeDecodeError`, now a `LogError` too. Records written before keep
  no checksum. The file's layout changes: see "Changed".
- The random-kill suite, `tests/chaos` (L-B2, G1): a process that drives an agent is killed with
  `SIGKILL` at every crash point of its script and at random moments, and resumed, on
  `JsonlJournal`, `SqliteJournal` and `PostgresJournal`; the outside world's own books say whether a
  side effect was repeated. It runs on every pull request, and larger every night, and prints the
  95% bound on the share of runs that go wrong. DESIGN.md has the numbers of a large run.
- Docs: a queue, timers and a UI are non-goals, and README and DESIGN say so; a change of a
  database layout is a forward migration, tested from the version before it, for which a test now
  requires a golden file (defaults taken 2026-12-26, owner to confirm).
- `MCPClient(pins={name: fingerprint})` and `MCPTool.fingerprint`, a SHA-256 of a tool's name,
  title, description, schemas and annotations as the server sent them. A tool that changed since it
  was pinned (the "rug pull") is listed without the server's new text, and every call to it is
  refused until the new fingerprint is pinned; a tool with no pin is left out (`rejected`). The pin is
  compared on the very connection and session that a call goes out on: a server that says its tools
  changed, was started again, or lost its HTTP sessions (a new deployment) is looked at again first,
  also when it gives the new session the id of the old one, again when it announces a change while it
  is looked at, and once more after an `auth` that took its
  time. What a server writes to stderr stays out
  of what the model reads when that look fails.
  Pins are opt-in: without them nothing changes and nothing new is logged. `examples/mcp_inspect.py`
  gains `--save-pins`, which prints all that a pin covers (`MCPTool.as_sent`) in plain ASCII, so no
  character that does not show can hide in it, and `--pins` (L-T4;
  ADR 0002).
- `StreamableHTTP(auth=...)`: an `httpx.Auth` for credentials that change, such as a token that is
  refreshed on a 401. What it adds to a request's headers or query is redacted from errors, a token
  endpoint that is down means "the call was not made", and it cannot have a request sent again that
  the server may have processed, nor a signed copy of it. An OAuth client and tool search are now declared non-goals, with what
  to do instead (T-7, T-8; ADR 0002).
- `examples/mcp_agent.py`: an agent that uses the tools of an MCP server, end to end, with a
  scripted model and a server of the standard library (`examples/tiny_mcp_server.py`); a test runs
  it (T-10). `examples/mcp_overhead_bench.py` measures the overhead of one tool call, in process and
  over MCP; ADR 0002 has the numbers (T-9).
- `meshloop.evals`: `Outcome.OUTAGE`. A trial whose run stopped at its own budget while its
  replies alone were under it (the provider's lost attempts, each charged at its reservation,
  spent the rest) is an outage, not a failure: in no rate, never reused, started over next time,
  and counted apart (`outages` on each case and the report, 0 in reports written before). The
  gate fails on outages as on errors (X1; ADR 0005, amendment X1). A report without outages
  leaves the counts out of its JSON, so an older meshloop still reads it as a baseline. Replies
  that cost exactly the budget spent it: that run is a failure, never an outage.
- `meshloop.evals`: the CI gate no longer fails on luck. A drop fails it only when it is larger
  than `max_drop` and an unchanged agent would hardly ever show it: two exact tests, of the mean
  and of the single cases (Holm's correction), fail an unchanged agent in at most 5% of
  comparisons between them, however many cases there are. Before, an 80% agent that had not
  changed failed 64% of runs at 40 cases x 5 trials. A case that falls from every trial passing
  to none, with two trials or more, always fails. At one trial per case only the mean gates. A
  suite too small to test does not pass for that reason: a loss of more than half of its pass
  rate fails, and so does any drop when its baseline has too few passes to lose. For an agent on
  a scripted model, `Report.compare(exact=True)` or the CLI's `--exact` counts every fall as real
  (N1; ADR 0005, amendment N1, with the measured false alarms and power).
- `meshloop.evals`: the gate fails on a changed or removed case unless
  `Report.compare(accept=...)` or the CLI's `--accept FILE` names it (E5; ADR 0005, amendment E5).
- `meshloop.evals`: every pass rate has its 95% interval (`pass_rate_interval` on a case and on a
  report, `pass_at_k_interval` and `pass_hat_k_interval` on a report, an "interval" column in the
  tables, and `wilson()`), and a comparison prints the smallest drop it could have caught next to
  its verdict, worked out case by case, since a case that never passes cannot fall (E4, L-E1).
  When no trial passed in the baseline, it says that there is no drop to detect.
- `python -m evals.power` measures the gate's false alarms and power, the table of ADR 0005.
- `meshloop.evals`: two graders. `called_with(tool, arguments)` checks the arguments the model
  sent, and `in_order(*tools)` the order of its calls (E14).
- CI: the `evals-gate` job gates a scripted suite (`evals/`) against a committed baseline, and
  fails when a planted prompt, tool, model or cost regression does not turn that gate red (E2, L-E2).
- `meshloop.evals`: a grader that raises is logged without its traceback, and the secrets of URLs
  in its error, or in the text of an assertion that fails its check, are redacted in the log, the
  trial's record and the report (N5).
- Two price warnings, once each, when a cost meshloop computes from `prices=` is known to be low:
  a reply from another model that has no price (priced at the sent model's), and a prompt past
  Claude Haiku 5.5's 100K-token price tier priced below the rate above it, at either rate (L-K2a:
  cost.md C-5, C-6). Only a dated snapshot of the sent model counts as the same model, so
  `claude-opus-4-5` answering for `claude-opus-4` warns; a router's `openai/` and Bedrock's
  `anthropic.` or `us.anthropic.` prefix do not make another model. The cost itself is unchanged. The third, C-4 (a 1-hour cache priced at the 5-minute
  write rate), already warns when the Agent is made (`_check_cache_prices`, cost.md G6).
- Tests: a conformance row and a proof row that spending exactly the budget stops the run (C-14);
  two golden logs paused by meshloop f4814ea (the products' pin) and `test_upgrade.py`, which
  continues them with today's SDK (X4); a test that feeds every golden log to every reader in
  `meshloop.evals` and requires them to cover every event type and stop reason (E13); and
  `test_products.py`, one test per product shape across modules: OpenTelemetry over the SQLite
  journal, an eval over MCP tools, memory under OpenTelemetry (X5).
- Docs: THREAT_MODEL.md says what is true today for memory (LLM08, ASI06), OpenTelemetry (ASI10), the
  secret registry, the sandbox and the taint gate, and lists the limits of each.
- Docs: DESIGN no longer says tool outputs are offloaded (the helpers exist; the agent's use is
  planned, L-C11: CTX-17); ADR 0006's measured table holds today's numbers (CTX-19); DESIGN says
  a JSONL lease never expires by design, and which journals' leases do (G16).
- Planted mutants (`scripts/mutants.py`): 115 small bugs under 48 claims, 2 to 5 each, and
  every one must make the claim's proof tests fail. Every guarantee of DESIGN.md's "Guarantees
  and their proofs" table (the headline claims) has its mutants, or a written reason why none
  can tell its tests apart (three claims). Each outcome is recorded in
  `scripts/mutant-outcomes.json`, and PROOFS.md's "Mutants" column is written from it as
  "killed k/n"; a claim with a mutant that survived, or was never run, reads "holds (weak)". A
  `mutants` workflow runs `mutants.py --check` nightly and on demand, and fails on a survivor
  or a record out of date; `tests/sdk/test_mutants.py` checks on every push that each mutant can
  still be planted and has a recorded outcome, and that every headline claim is covered. The
  runs found claims whose proof tests let a mutant live: the decision order (a loop before an
  approval; and three swaps that only other claims' tests caught), the run span (a span made
  under the caller's; a run span that says its trace id is random), and the cache-break count.
  Each was fixed with a new or newly marked proof test; all are now killed. Each outcome is
  recorded with a hash of what its mutant plants, so a mutant edited or retargeted since its run
  counts as never run: its claim reads "holds (weak)" and `test_mutants.py` fails until it is
  run again, instead of keeping the old mutant's "killed".
- The decision order is pinned by tests (`tests/sdk/test_decision_order.py`): every step of
  it is reached, and every pair of its steps is in one table: a log where both hold, which the
  earlier step decides (49 pairs), or the reason the two cannot meet (17). With a budget
  whose cost is unknown, a cancel still ends the run with `error`; a cancel that lands as the
  budget runs out ends it `cancelled`, not `budget`; `max_turns` comes before the breaker; a
  cut-off call is put to a person before any stop; a final reply, a refusal and a model
  failure that will not pass all come before any stop; a stop comes before a loop and before
  the calls of the last reply; and those calls are still answered before `max_turns`. Behaviour is unchanged: these
  were the documented order, now held by the claim's own tests. See
  [DESIGN.md](DESIGN.md#the-decision-order).
- `meshloop.otel`: every trace now has one root, a zero-length run span (`run`, or
  `run <agent_name>`) with the run context's ids and `langsmith.is_root`, that every segment
  hangs from: Langfuse documents that it needs one to build the trace, and LangSmith that it drops
  spans whose parent never arrives. The process that sees a run begin sends it (a hook made before
  the global tracer provider was set sends it too), and an export sends exactly one. The cost also
  goes out as `gen_ai.usage.cost` and `operation.cost`, the keys Langfuse and Logfire document.
  This was checked on the exported spans, against the backends' documentation: no live backend
  was tested, so what each one shows as a run's cost was not seen. With a tracer that is not
  the OpenTelemetry SDK's, no run span is sent, as before. See
  [ADR 0004](adr/0004-opentelemetry.md).
- `meshloop.context`: `estimate_tokens` (a request's size before it is sent, exact where the
  last reply's counts reach and bounded beyond), the offload helpers (`preview`, `handle_for`,
  `page`, the `read_result` tool schema) and `Compaction` (when a run summarizes, and how
  much) (ADR 0009, sections 2.11 to 2.13). The agent's own steps use them (L-C10 to
  L-C12).
- `meshloop.net`: `guarded_client(EgressPolicy(...))`, an httpx client that reaches only the
  hosts, ports and public addresses its policy allows, redirect hops, streams and DNS answers
  included, and raises `EgressDenied` (in `meshloop.errors`) before anything is sent. See
  [ADR 0010](adr/0010-security-modules.md) and [THREAT_MODEL.md](THREAT_MODEL.md).
- `meshloop.verify`: `Verdict`, `happened`, `did_not_happen`, `still_unknown`, the `Verifier`
  type and `run_verifier`, which runs a verifier under a time limit and turns anything but a
  verdict into `still_unknown`: the verdicts a side-effecting tool's verifier will give when
  the agent asks the outside system whether a cut-off call took effect (ADR 0009, part L).
  The agent does not call verifiers yet: `tool(verify=)` comes with the CORE train (L-C4).
- Two cache warnings for `AnthropicProvider`: the Agent warns, when it is made, if a model's
  `cache_write` price fits the other cache lifetime's rate, and the provider warns once per
  model when a later call reads nothing from the cache although its prefix is long enough.
  The provider names its cache lifetime (`cache_ttl`).
- The `inferroute` preset reports costs (`reports_cost=True`): InferRoute's `cost_usd` and its
  routed model (`x_routing.model`) are logged, so a budget there needs no prices.
- `PostgresJournal` (`meshloop.journal_postgres`, the `postgres` extra): the runs of many
  machines and many tenants in one Postgres database, with fenced leases on the database's
  clock, the key `(tenant, run_id, seq)`, and row-level security with a key per tenant. Its
  `FencedError` is the one in `meshloop.errors`. See [ADR 0008](adr/0008-postgres-journal.md).
- `SqliteJournal` (`meshloop.journal_sqlite`): every run's log in one SQLite file, shared by
  the processes of one machine, with leases that expire and an epoch that fences out a
  stale writer. See [ADR 0003](adr/0003-sqlite-journal.md).
- `FencedError`, a `LogError` in `meshloop.errors`: the journal refused an append because
  its caller no longer holds the run's lease. `meshloop.journal_sqlite.FencedError` is the
  same class.

### Changed

- The warning that the prompt cache reads nothing back comes from the agent, for every provider, and
  no longer from `AnthropicProvider`, which only knew its own. It names the call and the run. Code that
  uses `AnthropicProvider` without an `Agent` no longer gets it. A provider may offer
  `cache_minimum(model)`, the shortest prompt it caches (C-1).
- A model name with a date (`claude-haiku-5-5-20261101`) is priced as its model wherever a name is
  priced. In one model's part of a reply it had no price, so the cost was unknown and a run with a
  budget ended in `error`. A router's dated answer now gets its own model's price instead of the
  sent model's. The evals' check that a budget can be measured finds a price the same way. Beside
  `fallbacks="default"`, the agent's own price under a dated name is not taken for the fallback's
  (COST-N1).
- When `prices=` has several prices for the model that answered and they differ
  (`{"x/dear": ..., "y/dear": ...}`), the reply's cost is unknown, and a run with a budget stops. Before,
  the reply was charged at the sent model's price, which could be a hundred times too low. The warning
  names the prices that differ (COST-N1).
- A hook, `approve()`, `on_event` or `on_delta` that does not answer within 600 seconds is cut off
  (`Agent(hook_timeout_s=...)`, None waits for ever). One that hung held the run, and its lease,
  for ever. A hook that is cut off counts as one that raised `TimeoutError`; an `approve()` that
  is cut off is no answer, so the run pauses for a person. A hook that is not `async` cannot be
  cut off (HL-3).
- At most 16 calls of one reply run at the same time, and the others wait for a free place
  (`Agent(max_parallel_tools=...)`, None for no cap). A reply that asked for 200 lookups started
  200 at once (T-19).
- `recovery.scan` also reads the logs of runs that wait for a person, to tell which parent waits
  for which child. It never continues them.
- Runs started from now on record `limits.max_tool_calls`, and a pause writes `run_paused`: an
  older meshloop refuses such a log. Do not roll back over open runs. Older logs load and fold as
  they did.
- A bug in an `on_tool_result` hook no longer turns a side effect that worked into one whose
  outcome is unknown. The call gets its result, with a text that says that it is done and that its
  output was kept back, and `arun` then raises the hook's exception. Before, the call stayed open,
  and a person was asked what a call did that was known to have worked. A read-only call still
  runs again (RT-5). Once the hook has raised, no other call of the reply starts, also after a
  read-only call, where the next side effect used to run: the next `arun` runs the rest. When the
  tool returned `StopRun`, the stop is stored, and `result.error` names the tool, not the reason.
- `max_context_tokens` now holds the request and its reply: `max_output_tokens`, when it is set, comes out of
  the limit, as it does out of the model's window. A run can reach `context_full`, or compact, that much
  sooner; before, the server refused such a request. `max_output_tokens` at or over the limit is a
  `ConfigError` (CTX-N2, ADR 0011).
- A request that has not been counted yet is no longer refused at one token per byte, about four times the
  size of English. The provider's own count decides, or a careful estimate, about twice the real size, with one
  WARNING per `arun` that names it. Requests go out that ended the run `context_full` before. A budget still
  reserves by the bytes (CTX-12, ADR 0011).
- A server that refuses a request as too long (HTTP 400, 413 or 422) ends the run `context_full`, or makes it
  compact, instead of `error` (CTX-N1). Code that looks for `error` after it must look for `context_full`.
- A page that `read_result` shows has the trust of the tool whose result it is. Before, storing a long result
  of a trusted tool turned it into outside text, and the taint gate asked a person about it. An open run whose
  prompt held such a page breaks its prompt cache once (CTX-N3).
- Memory recall puts facts that are still true before those that ended, in `MemoryContext`, in `memory_search`
  and in `GraphitiMemory`, which now searches four times as many facts as it returns. Before, old versions of
  a fact could take every slot (CTX-6, ADR 0006).
- `Compaction(max_summary_tokens=)` is by default an eighth of the room the conversation has
  (`max_context_tokens` less `max_output_tokens` and the 2,048-token margin), from 256 to 4,000, not 2,000: a
  model that thinks needs room for its reasoning, and in a small room a summary has to be small to be worth
  its call. `Compaction.summary_tokens(room)` gives the number. A size that leaves no room for what it
  summarizes, with the reply's room counted, is a `ConfigError`.
- With `TaintGate(mark_untrusted=True)`, the default, a request's size starts from the provider's count of the
  last one. Before, the marks hid that the one continues the other, so a guarded run was measured by its
  bytes on every turn: it ended `context_full` at under half its window, and reserved its whole prompt again.
- A cancel that arrives while the provider counts a request's tokens stops the run before the model call.
- `TaintGate`, value mode, asks more. After outside text it asks about an address, a URL, an IP
  address, an IBAN, a number of 9 digits or more or a wallet address that no trusted text spells out:
  a page can write one backwards, in words or in any code, and the model works it out. The words must
  stand together and in order, so a page cannot choose a domain made of the user's own words. It also
  asks about a side effect with nothing to check: no arguments, or only switches (`true`, `1`, `"yes"`,
  null), blank texts and texts shorter than `min_chars` (SEC-20; ADR 0010, J).
- `TaintGate`: the descriptions and schemas of an MCP server's tools are outside text from the first
  turn on, so in run mode such an agent asks about every side effect. Once you have read them, pin
  them and pass `trusted_sources=["descriptions"]`, or make the client with `trusted=True`. Give
  `check` and `explain` the agent's tools (`gate.explain(records, call_id, agent.toolbox)`) to have
  these reasons named. A single plain word, a choice of an enum or a short number that a description
  also has does not ask, so an ordinary description ("state is open or closed") holds up no honest
  `state="open"` (SEC-19).
- `TaintGate` reads text written in Unicode tag characters, which no screen shows (SEC-19).
- `always_ask=` asks about `true`, `false`, null and empty values too. Before, it never asked about a
  boolean argument.
- More vendors' keys become `***` in errors, in what a verifier says and in meshloop's log lines:
  Groq, xAI, Perplexity, Replicate, ElevenLabs, Pinecone, Tavily, LangSmith, Databricks, Google OAuth,
  Vault, Supabase, SendGrid, Mailgun, Shopify, Notion and others, and the value after "API key
  provided:" (SEC-22; ADR 0010, H).
- `JsonlJournal` on Windows: a write without the run's lease holds `<file>.lock` while it writes, so
  of two writers at one place one is refused with `LogError`. Before, only a size check stood between
  them, and both could be told that their record was stored while the log kept a pair that no reader
  accepts. Found by `journal_kit`'s "one-winner" check on the Windows job.
- Secrets outside a URL's query no longer reach the log, the model or the journal through a tool's
  error: a key in a URL's path (a Telegram bot's token, a Slack webhook) or fragment, a `Bearer` or
  other `Authorization` header, a cookie, a database URL's password (also with a `/` in it),
  `password=` and names like it, private keys, and tokens with a known vendor's prefix. Also when the
  standard library quotes only a part of the URL: the path (`InvalidURL: URL can't contain control
  characters`), or a password it took for a port, also one with a quote in it. They are removed
  before the error is cut, a `ToolFailure`'s long text included. Of a very long error only the start
  is searched (64 KB; a million characters of a `ToolFailure`, or the tool's `max_output_chars` if
  that is more), and what follows is dropped, with a note that says so; a secret with spaces in it that
  stands at that point does not keep its first words. A quoted value whose line ends in a backslash is
  hidden too. `password=None` and an empty value stay. A long generated-looking part of a URL's path, a UUID included, now reads `***` in an error
  (N6, SEC-2; ADR 0010, H).
- A verifier's failure is logged as one redacted line, with its traceback at DEBUG only; it was
  logged with the raw traceback at WARNING. The reason or note in its verdict is redacted too, so
  the model and the journal do not get the secret either. The result it reports for a call that
  happened is kept exactly, apart from registered secrets (N5, SEC-2).
- `SqliteJournal` files get layout 2, for the checksums (L-J1a). Upgrade step: stop every old worker
  of a file before the first new one writes to it. That first write migrates the file (reading
  alone does not), there is no way back, and an older version then refuses the file: an old worker
  that is still running can store nothing more, so a side effect it is in the middle of is left
  without a result, and its run waits for a person.
- `MCPClient` checks a call's arguments against the tool's `inputSchema` before it is sent, and a
  structured result against its `outputSchema`. Before, `add("2", "3")` on an integer schema came
  back as `"23"`. A mismatch is an error the model reads: `bad_arguments`, with nothing sent, or
  `exception` with what the tool returned. `call_tool` raises `ValueError` and `MCPProtocolError` for
  the same, once `tools()` has read the schemas. Behaviour changes: a server that turned `"5"` into
  5 itself no longer gets the chance; a tool that declares an `outputSchema` and sends no structured
  result is an error, as in the official SDK; a tool whose schema is not valid JSON Schema is listed
  but refused (`MCPTool.refused` says why), so a run paused on such a tool cannot be resumed
  (`ReplayError`); arguments too large to check (a list of about 100,000 items) are not sent, while
  a result too large to check, or an `outputSchema` over `max_schema_chars`, is passed on and says
  that it was not checked. A `pattern` is judged only when it is all of a short grammar that every
  engine reads alike (ADR 0002 has it); any other, such as one with a lookahead or a flag, refuses
  nothing, and neither does any pattern on a text that engines read apart, such as one that ends in a
  newline. `MCPClient(check_schemas=False)` leaves the checks to the server, as
  before (T-4; ADR 0002).
- `OpenAICompatible`: a `Retry-After` longer than `max_retry_after_s` (60 s) ends the call at
  once, as `AnthropicProvider` already did. It used to wait 60 s and try again, twice, for a quota
  that resets hours later, then fail anyway. The error stays retryable.
- `SqliteJournal`: a worker that starts while SQLite is deleting its rollback journal (or the
  WAL) no longer fails with `StorageError` "has 0 names (hard links)". The file is gone, not
  linked twice. Seen once when eight workers started on one new file.
- Copies of one call (same tool, same arguments) in one reply to an `idempotent` tool now
  share the first copy's idempotency key, and run one after another, each once the one before
  has a result: a payment API that drops a repeated key charges once, where before each copy
  had its own key and every copy charged (HN1, T-2). The fold accepts a copy's start under the
  first copy's key only after that copy has a result. Upgrade note: a log in which copies share
  a key cannot be read by an older meshloop (`LogError`, even in `aget`), so do not roll back
  over runs that are still open.
- A tool's failure is logged as one line, `Type: text` with the secrets of the URLs in it
  redacted, and no traceback; the traceback, redacted the same way, goes to DEBUG only. Before,
  the raw text and its traceback went out at WARNING, which Python prints to stderr even with
  no logging set up, so an API key in a URL that an HTTP error quoted reached the console
  (T-3, SEC-2).
- `MCPClient`: `readOnlyHint` and `destructiveHint`, like `idempotentHint` before them, count
  only for a server created with `trusted=True`, as the MCP spec asks. An untrusted server
  that called its `delete_file` read-only switched off both the approval and the
  `tool_started` record. Every tool of an untrusted server is now a side effect that needs
  approval until a `ToolPolicy` says otherwise, for example
  `policies={"search": ToolPolicy(read_only=True)}` (T-1, ADR 0002 question 2). Upgrade note:
  the tool rules are part of a run's fingerprint, so a run started before this change over an
  untrusted server whose `readOnlyHint` or `destructiveHint` set any tool's flags cannot be
  continued after it
  (`ReplayError`). Finish or cancel such runs before upgrading, or rebuild the old flags with a
  `ToolPolicy(read_only=..., requires_approval=...)` for each of those tools.
- `AnthropicProvider` sends a forced `tool_choice` (`"required"` or a named tool) as `auto`,
  with one warning per model, to the models that answer it with a 400 (Claude Opus 5.5,
  Sonnet 5.5, Fable 5.1 and 5.2, Mythos 5.1 and 5.2). Before, a run with
  `tool_choice="required"` on those models failed at its first call (X2).
- `OpenAICompatible.stream()` cuts a stream that stalls: once its first piece was shown, no
  event (keep-alive comments do not count) for `read_timeout_s` (600 s) ends the attempt.
  Before, nothing bounded a stream once its first piece was shown, so a server that kept
  sending keep-alive comments held the run for ever (HN10). `stream_timeout_s` (new, None by
  default: off) bounds a whole attempt for a caller that wants a hard limit. Behaviour change:
  a stream that sends no event for `read_timeout_s` after its first piece, which used to wait,
  now fails with a `ProviderError` that is charged and not retried; a long reply that keeps
  writing is never cut by default. Only the time spent waiting on the server counts toward the
  stall limit: the time the caller spends with a piece (a slow async `on_delta`, a UI pushing
  back) does not, so a slow caller never cuts a healthy stream. `stream_timeout_s` is a
  wall-clock limit and counts the caller's time too.
- `OpenAICompatible` reads InferRoute's `X-InferRoute-Billed` header on an error reply. With
  `maybe` or `yes` the call is never retried automatically, even on a 502, 503 or 504: the
  `ProviderError` says the call may have been billed and counts the attempt as lost, so a call
  a provider already charged for is not paid again unasked. The run then stops open, with
  `provider_unavailable` and the attempt charged at its reservation, and `arun(run_id=...)`
  continues it from its log; it used to finish with `error`, and starting over meant paying
  for every earlier call and repeating every side effect (N2). The same holds for a 200 that
  fails with the header on it (an error object in the body, a stream cut off), and a long error
  page no longer cuts the note off the message. With `no` the status's retry rule
  holds and the attempt is not counted as lost. A reply without the header keeps today's rule.
- CI pins every GitHub Action to a full commit SHA, with its version in a comment, and
  Dependabot (`.github/dependabot.yml`) proposes updates to the actions and the Python
  dependencies each week. `SECURITY.md` says how to report a vulnerability privately
  (SEC-9, SEC-11).
