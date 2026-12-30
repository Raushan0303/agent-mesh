# 0011: Compaction in the loop

- Status: proposed; defaults taken 2026-12-27, owner to confirm
- Date: 2026-12-27

## Context

A run stopped with `context_full` when its conversation no longer fitted, however well it was going.
Forty tool turns of a few thousand characters are enough. ADR 0009 left the way out for later: replace
the old turns in the prompt by a summary, and go on.

A summary is lossy, costs money, and is written by a model. So the record has to answer: what may never
be lost, who decides when, what a crash does, and what each provider accepts afterwards.

## Decision

**1. Only the prompt gets shorter.** The log keeps every turn, and `result.messages` is the whole
conversation. Two folds of one log: `RunState.messages()` is what happened, `request_messages()` is what
is sent.

**2. The choice and the summary are events.** Before a model call, the decision order has one more step,
`compact`, after every stop and before `context_full`. It writes

    compaction_requested: turn, through_turn, reserved_usd, attempt_id
    context_compacted:    turn, through_turn, summary, actions, usage, cost_usd, model,
                          latency_ms, lost_attempts
    compaction_failed:    turn, error, status, retryable, lost_attempts,
                          replied, usage, cost_usd, model

`compaction_requested` is written before the call leaves, as `model_requested` is, so a summary is
reserved, counts in the budget, and is seen after a crash. `through_turn` is in it, so the choice is on
record before it is paid for. From `context_compacted` on, every request is built from what that event
holds and from nothing else: a resumed run sends the same bytes, whatever its own `compaction=` says.
The new fields have no defaults, since no older log has these events.

**3. The log decides when.** The trigger reads the size the provider reported for the last call, the bytes
added since, and the settings. No clock. So a run that died anywhere makes the same choice when it goes on.
At most one summary is paid for again: one whose reply was lost. Two details:

- *The last call is measured as it was sent*, with the taint gate's marks. Compared without them, a marked
  request never seems to continue the last one, and its size would be a guess on every turn.
- *A free count comes before a paid summary.* When the trigger has not fired and only an estimate says that
  the request does not fit, a provider that can count is asked first. Its count is not in the log; the choice
  it leads to is (`compaction_requested`).

**4. What is never summarized away.**

- *The task.* The run's input stays word for word at the top.
- *Side effects already done.* `actions` lists them, one line each, from the log and not from the model:
  what was asked and what came back. The model is told of a refund whatever its summary forgot. The last
  20 are shown, 200 characters of arguments and of result each. Older ones are shown with their arguments
  only, as long as the whole list takes no more room than half of the largest summary; the oldest are counted
  by tool. No list can hold every action of a long run, so the list is a help and not the guard: that is
  point 13.
- *Anything open.* The step comes after the ones for pending calls, approvals and cut-off calls, so a turn
  is only summarized once each of its calls has a result.
- *Where text came from.* The taint gate reads the log, so everything the run read still counts. The
  summary itself counts as outside text (source `"summary"`) once the turns behind it had read any, and is
  marked like it.

**5. Two shapes, by what the turns carry.** A provider that signs its reasoning (Claude's thinking blocks)
binds it to the history before it: sent again behind a history that changed, it is refused or ignored. The
API's own compaction drops everything before its summary for this reason. So:

- *keep-tail*, when none of the turns to keep carries provider reasoning: the summary, then the last
  `keep_turns` turns as they were;
- *whole prefix*, otherwise: the summary stands for every turn, and nothing signed is sent again.

Turns are kept or replaced whole, so a tool call never loses its result. Nothing is stripped from a turn:
an edited turn is one the provider may refuse.

**6. One user message.** The input, the summary and the actions are one message. Two user messages in a row
are refused by the chat templates that want the roles to take turns (Mistral's, Gemma's).

**7. The summary call.** The same system prompt, tools and messages up to `through_turn`, then the
instruction: it starts with the bytes of an earlier request, so it reads the provider's cache. It asks for
free text (no output schema, and a forced tool choice becomes `"auto"`). Claude's API writes both into the
prompt, so for an agent with an `output_type`, or a tool choice that is still forced, this one call pays for the
conversation as new text and not as cached text. Asking with the schema on would keep the cache, but the summary would
have to be an object of the caller's own shape. So it costs what it costs, once per summary, and the
`"rent_or_buy"` rule prices it so (COST-N7). A tool call in its reply never
runs. A reply that is empty, cut off, declined or a tool call is not used (`compaction_failed`). It was
answered all the same, so the event says so (`replied`) and holds its tokens and its cost. Only an attempt
without a reply counts at the reservation. After a tool call, the next call for that summary has the tool choice
`"none"`: a model that answers the same question in the same way would call it again. On Claude's API that one
call reads the conversation as new text.

**8. It cannot spend for ever.** A summary is asked for only when the turns it would newly replace are at
least twice its largest size. A turn asks at most 3 times. While the next request still fits, only an outage or a
crash is tried again: one unusable reply, or one call that the server refused, ends the turn's tries, since the
run can go on without a summary. Such a turn, or one that used up its tries, is one that failed, and after 3 of
them in a row the run asks no more until it would end otherwise. So at most 12 summary calls in a row fail,
however many turns the run has. The breaker, the budget and `max_turns` hold as before; a summary is no turn.

*When the run would end otherwise, it asks again after an unusable reply* (CTX-R8), inside the same 3 tries. The
first version ended the run there after one empty reply, though the same question asked again brought a summary.
After a summary that was cut off, the next may have twice the largest size, or the same size when no call with
the larger one fits; a second cut ends the tries. A model that declined, or a provider's filter, is not asked
again, and neither is a server that refused the call, with one exception: when it refused the larger size, the
first size is tried once more, since a small model may not be able to write twice as much. The log does not say
why a call was refused, so a refusal for another reason gets that one call too, and no more: it is the third.
The error of a run that ends names each reason once. Each try is reserved, logged and paid for as any call, so
the budget bounds them. What to try next is read from the log (the words of `compaction_failed.error`, which are
fixed), so no new field was needed and a resumed run tries the same.

*Older logs.* One that holds a single failed summary folds as it did. A run that goes on from it has the rest
of its 3 tries. One that ended `context_full` after it stays ended until a raise. **A replay of that last kind now
reads as changed**: today's agent asks again where the recorded run ended. Record such a case again. A replay in
which the run went on without a summary does not change.

**9. When the run would end otherwise**, the turns the policy would keep may be summarized too. After a
server said "too long", or a reply filled the window, the whole conversation is not sent again as it is to be
summarized, since it was just shown not to fit: then a shorter prefix is. When that does not do, because
signed reasoning needs the whole conversation or one long result is all that is too much, the last results
are cut in the summary call to their first 1,500 and last 500 characters. Nothing signed comes after them, the
cut says what it left out, and the log keeps them whole. When that does not fit either (many results, each
too short to cut), all turns but the newest are summarized: that call holds no more than the request the newest
turn answered. The newest turn is then kept as it is, so this is not done when it carries signed reasoning. A
reply that filled the window by itself leaves nothing to cut, so that run ends.

When all of these are too long, the turns are small: leaving out one or two of them does not make room for the
summary and the instruction (CTX-R7: with the default settings, turns of about 100 to 1,000 tokens after a
server's refusal). Then the longest prefix whose call fits is summarized, and the turns after it are kept. It is
found by halving, so a run of 1,000 turns builds about 10 requests to find it. Where sizes are only estimates (no
usage reported, or changing models behind a router), it can settle for one that is a little shorter. It never
leaves a turn with signed reasoning behind the summary, but the summary may end with that turn, and it too has to
be worth its call (point 8). Each summary covers more turns than the last one, so this cannot go round in circles.

*A recorded run that ended `context_full` where such a summary would have fitted now replays as changed*, at its
end.

**10. Off by default.** `Agent(compaction=Compaction())` turns it on, and needs `max_context_tokens`. It
changes what the model knows and adds paid calls, and nobody should get either by upgrading. Compaction is
not in the fingerprint: an open run may be resumed with it, which is how to rescue a run that is about to
fill its window. An eval's key holds it, since it changes what a run does.

**11. The largest summary is a share of the conversation's room.** That room is the limit, less
`max_output_tokens`, less the margin of 2,048 tokens that every estimate adds. `max_summary_tokens` is an
eighth of it unless it is set, from 256 to 4,000. With one fixed size, the rule of point 8 kept every run in a
window of 18,000 tokens or less from ever compacting, and a share of the whole window did the same where the
reply's room is large (8,192 tokens with 4,096 for the reply). Settings under which no summary could ever be
made are a `ConfigError`: twice its size, which is the least it replaces, has to fit in the conversation's
room, and beside the summary itself in the call for it. A run that ends `context_full` with compaction on says
why it asked for no summary.

**12. Reading something again after a summary is no loop.** A summary takes tool results out of the prompt,
so the model has to ask again for what it still needs: the rules of the job, once in each window. The loop
check counts a repeat only when the earlier result was still in the prompt when the model asked again. A loop
within one window is caught as before, and one that kept turns carry across a summary is too. A model that
asks for the same large result so often that there are never `loop_limit` repeats between two summaries is
left to `max_turns` and the budget.

*A side effect is counted over the whole log*, whatever was summarized in between. If a summary started that
count again, the run could pay in every window without end. An ask that was held back (point 13) is not
counted: it did nothing, and the model could not know that it was a repeat. The rule is the loop check's and no
more: a payment whose result differs each time (a new receipt number) is never a loop. A tool that only reads
but is marked `side_effect` is counted this way too: mark it as what it is.

**13. A side effect that a summary hid is not done again in ignorance** (CTX-N4). A model that no longer sees
that it refunded an order may refund it again in good faith, and nothing outside would stop it: a new call has a
new idempotency key. In a test, a scripted model did so with every refund that its prompt no longer showed. The
log knows. So when the model asks for a side effect that was done in a turn a summary replaced, and nothing in
the prompt tells of it, the call does not run. The model reads what became of the earlier call instead, and that
the call will run if it makes it again.

- *The same ask* is loose on purpose. Two calls to a tool are the same ask unless they give one argument two
  different values, at any depth. What only one of them says, and a null, is no difference. The arguments are
  compared as they are written and as the tool reads them (`"7"` is 7 to a tool that takes a number). The first
  version used the rule for copies (`_copies.py`), which keeps `{"order": 7}` and `{"order": 7, "note": null}`
  apart inside a pydantic argument: nine of nine refunds were paid twice (CTX-R1). That rule drops an action
  when it matches, so it must be strict. This one costs a turn when it matches, and a payment when it does not.
  Nor does it read defaults from a schema: an MCP server need not say what they are.
- *A repeat on purpose runs.* A second refund, or the tests after a change, costs one turn more: the first ask
  shows the old result, and the very same call after it runs, under the tool's own rules and a key of its own. A
  call that is only like it may be held once more, when another action like it is still hidden: each is told of
  once. Without compaction nothing changes, and neither does a repeat of what the kept turns still show.
- *What the model is told* names the earlier call with its arguments and says what is known: that it was done, that
  it failed after a part of its work, or that it was cut off and what a person reported about it, which may be
  that nothing was done. The last of several is told of first (CTX-R5).
- *A long earlier result is cut to its two ends*, so that all that is held back in one reply takes at most half
  of the conversation's room. Shown whole, one longer than the window brought on the next summary, which hid it
  again before the model could ask once more: 59 paid summaries in 60 turns (CTX-R3). In a window so small
  that even this happens, `loop_limit` replies in a row that only ask for what is held back end the run.
- *Nobody is asked.* A question for each would stop a run that a sentence can put right, and an agent without
  `approve=` or a journal could not go on. A tool that needs approval still asks about the repeat that runs.
- *It holds after the next summary too*, in another process, and in one whose agent does not compact: it reads
  the log only. The result is stored as `tool_finished` with `error="blocked"` and `repeats`, the id of the
  earlier call. No hook sees the call, since nothing of it happens.
- *What it does not know*: that two values mean the same. A refund with another wording in its `note` is
  another call. An agent that runs as a tool has only free text to go by, so every new wording of its task is
  another call and another run (CTX-R9). Give a tool that acts `requires_approval`, or let it check by the order
  number itself, also inside such an agent. An
  action that failed did nothing, and one whose outcome is unknown stops the run before any summary.
- *Not chosen*: to hold back every later repeat until a person says yes. That stops honest work in runs that
  compact and not in the same runs with a larger window.
- *A recorded run from before this rule* that did a hidden side effect again loads and folds as it did, and
  replays as changed at that call: today's agent would hold it back. Record such a case again (CTX-R6).

**14. A full run goes on when it gets room** (CTX-N5). A run that ended `context_full` takes
`raise_limits=RunLimits(max_context_tokens=...)` also when it never had that limit (its server refused the
request), and the same number again when the agent now compacts. Then it summarizes and goes on. When no summary
can be asked for, because the agent has no compaction or signed reasoning needs the whole conversation, a
request that a server refused is sent once more under the new limit, since a server can be started with a larger
window; when it is refused again, that cost nothing (CTX-R4). A raise under which the run would end again at
once is a `ValueError` and writes nothing.

One case stays shut: signed reasoning, a server that refused the request, and last results too short to cut. No
summary can be asked for there, so only a larger window helps.

The raise also gives the turn its tries back, for summaries and for the request itself. A run whose summaries
were cut off goes on with a larger `max_summary_tokens`, and one whose summary calls got a 400 goes on once that
is put right, in the same window (CTX-R2). A summary that was paid for and not usable is not bought again by the
same raise sent twice: `compaction_failed.request_hash` names the call, and nothing is written when the next one
would be the same as one of those since the last reply. It takes the caller's word because a resume that says
nothing never opens a run that ended.

## Also decided here: the limit itself

- **Room for the reply.** A server counts the reply's room with the request, so `max_output_tokens` comes
  out of the limit. Without that setting no room is known, and none is kept.
- **A first request is not refused at four times its size.** One token per byte is a bound, and English
  holds about four bytes to a token. When only the bound says that a request does not fit, the provider is
  asked (`count_tokens`: free on Claude's API; a function of yours on an OpenAI-compatible server,
  `OpenAICompatible(token_counter=)`). When it cannot say, a careful estimate decides, and one WARNING per
  `arun` names it. The estimate counts plain words at a token for three letters and every other byte as a
  token. In a check made once, by hand, against GPT-2's tokenizer, that was 1.3 to 2.2 times the real count
  on prose in eight languages, code, JSON and ids. Random lower-case letters came out up to a fifth too low,
  so it is an estimate and says so. (The tokenizer's files are not in this repository, so neither is the
  check: take the numbers as a guide, not as a test.) The call for a summary goes by the same rules and the
  same warning. A budget reservation still starts from the bound: money keeps the stricter number.
- **A server's "too long" is `context_full`.** `ProviderError.too_long`, stored as
  `model_failed.too_long` when it is true (any other failure is stored exactly as before, so an older
  meshloop still reads it). The wordings of the known servers are in `providers/_too_long.py`. One it does
  not know still ends as `error`.
- **A count has 30 seconds** (`COUNT_TIMEOUT_S`, or `hook_timeout_s` when that is shorter). A `count_tokens`
  that hangs would hold the run and its lease. The careful estimate takes its place, with a WARNING (CTX-N8).
  Python can only ask a coroutine to stop: a counter that swallows `CancelledError` still holds the run.
- **Behind a router**, each reply comes from a model with another name than the one asked for, so its count is no
  bound for the next. Every byte was estimated again, and a run with a limit of 100,000 ended at 36,000 tokens.
  Now the larger of the last two replies' counts, a quarter more, and the careful size of what is new is used when it
  is lower. It is an estimate, warned of like the other. Two models that take turns are both in it; a third one
  whose tokenizer makes over a quarter more tokens is not. `token_counter=` gives an exact count (CTX-N7).

## Alternatives

- *Claude's server-side compaction* (beta): the API summarizes and returns a block to send back. Not used:
  it works on one provider, the choice is made where the log cannot see it, and the block would have to be
  carried through every resume. The step here works on every provider, Claude included.
- *Cutting old tool results only* (context editing): cheaper, but it breaks the prompt cache at each cut and
  cannot be done behind signed reasoning. `offload_over_chars` keeps long results out from the start.
- *Editing the messages in the log*: breaks replay, the audit and the taint gate.
- *A second, cheaper model for the summary*: would need its own reservation, price and cache. Not built.

## Measured

`benchmarks/long_run.py` pays 400 orders with a scripted model and a stand-in server that refuses any request
without room for its reply (`benchmarks/results/long-run-400orders.json`; free, no network). The window is
32,000 tokens, the settings are `Compaction()` with its defaults, and `max_output_tokens` is 1,000.

| Run | Ends | Turns | Conversation | Refused | Summaries (paid) | Rules read | Kills | Orders paid (twice) | Tokens on summaries |
|---|---|---|---|---|---|---|---|---|---|
| no compaction | `context_full` | 60 | 0.9 windows | 0 | 0 | 1 | 0 | 29 (0) | 0% |
| compaction | `answer` | 820 | 12.0 windows | 0 | 18 (18) | 19 | 0 | 400 (0) | 3.9% |
| with signed reasoning | `answer` | 820 | 12.7 windows | 0 | 18 (18) | 19 | 0 | 400 (0) | 4.2% |
| killed again and again | `answer` | 820 | 12.0 windows | 0 | 18 (35) | 19 | 102 | 400 (0) | 7.3% |

Every request of the killed run is, byte for byte, one that the run nobody killed sent too. The rules are the
same call each time, read again after each summary (point 12).

**This proves the mechanism, not quality.** The model is a script whose summaries hold all it needs but the
rules, and their text is short. How much
a real model loses in its own summaries, on a real task, was not measured.

## Not goals

- **Sub-agent context.** What a parent agent passes to a child, and what comes back, is the application's:
  a child is a run of its own with its own log, limit and compaction. meshloop shares no context between runs.
- **Provider-side compaction and context editing.** See the alternatives. A provider that does it unasked is
  outside what the log can promise.
- **Judging a summary.** meshloop checks that there is one, not that it is good. Measure that with
  `meshloop.evals`: the agent's key changes with `compaction=`, so a suite compares the two.

## Consequences and limits

- One planned prefix-cache break per compaction. It is not in `result.prefix_breaks` or
  `prefix_break_causes`, which are about accidents, and no warning speaks of it (COST-N6);
  `len(result.compactions)` counts these. When something else changed in that call too, such as the system
  prompt, the warning says so.
- `Compaction(max_summary_tokens=)` is an eighth of the conversation's room by default, at most 4,000 (it was
  2,000 while nothing used it): a model that thinks spends them on its reasoning too, and a summary cut off there is paid
  for and not used. In a small window a thinking model may need more: set it. A run that would end gets twice as
  much once (point 8), but it has paid for the summary that was cut off, and does so again at the next one.
- The defaults are tested in windows from 8,192 tokens up, with up to half of the window for the reply, and in
  one of 6,000 with 500 for the reply. In a smaller room one tool result of a few thousand characters may be all
  that fits, and a run can end `context_full` after a few summaries. When less than 512 tokens are left for the
  conversation the defaults are a `ConfigError`.
- A result that is longer than the window reaches the summary cut to its two ends (point 9), so its middle is
  lost to the model: use `offload_over_chars`, which pages it. A model that asks a tool that only reads for the
  same giant result after every summary is stopped by `max_turns` and the budget only.
- With signed reasoning the whole conversation has to fit once more, in the summary call. The trigger (0.8 of
  the limit) leaves that room in most runs, and not in every one: in a window of 32,000 to 64,000 tokens, one
  reply that brings many results of fewer than 3,000 characters each can use it up, and the run ends
  `context_full` while a summary could still have helped. Nothing is lost or done twice; a larger
  `max_context_tokens` goes on with it. With such a window and such tools set `Compaction(trigger=0.5)`, or
  `keep_turns=0`. A run that a server has already refused as too long has it only when its last
  results are long enough to cut. And an early summary that was no use is not asked for again in that turn: when
  the next turn brings more than the room that is left, no call holds the whole conversation, and the run ends.
- A server that cuts a long prompt silently (Ollama does, at `num_ctx`) never says "too long". Set
  `max_context_tokens` to the size it was started with.
- Three provider outages in a row at a hard limit end the run `context_full`.
- An older meshloop refuses a log with these events, or with `tool_finished.repeats`, which is stored only when a
  call was held back, or `compaction_failed.request_hash`. Do not roll back over open runs that compact.
