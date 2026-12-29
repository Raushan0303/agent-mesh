# 0001: How a run counts tokens and money

- Status: accepted; amended 2026-12-27 (prices with steps, cost per model, what bounds
  a budget besides a model call, non-goals)
- Date: 2026-12-24

## Context

Every model call stores a `Usage` inside its `ModelResponded` event, and the run's cost is
a fold over those events. The log is durable, so what each field *means* is a permanent
choice. After the first release, changing the meaning of `input_tokens` would silently
change every cost computed from old logs.

Providers disagree about what "input tokens" means:

| Provider | Prompt count | Cache reads | Cache writes |
|---|---|---|---|
| OpenAI, vLLM, Groq | `prompt_tokens`, includes cached | `prompt_tokens_details.cached_tokens` | not reported (no write charge) |
| OpenRouter | `prompt_tokens`, includes cached | `prompt_tokens_details.cached_tokens` | `prompt_tokens_details.cache_write_tokens` (models with write pricing) |
| DeepSeek | `prompt_tokens` = hits + misses | `prompt_cache_hit_tokens` | not reported |
| Anthropic Messages API | `input_tokens`, **excludes** reads and writes | `cache_read_input_tokens` | `cache_creation_input_tokens`, split by TTL in `cache_creation` |
| Anthropic's OpenAI-compatible endpoint | `prompt_tokens` | always empty | always empty: that endpoint does not support prompt caching |

Prices differ in the same way. Cache reads are discounted everywhere: Claude Opus 5.5
charges $0.20 per million cached tokens against $4 for fresh ones. Anthropic also charges
a premium to *write* the cache: 1.25 times the input price for a 5-minute entry, and 2 times
for a 1-hour entry.

## Options

**A. Inclusive.** `input_tokens` counts every prompt token. `cache_read_tokens` and
`cache_write_tokens` are parts of it, never added on top.

**B. Exclusive.** This is Anthropic's style. `input_tokens` is only the uncached part, and
a reader adds the three counts together.

**C. Raw.** Store each provider's own usage object, and normalise it when the log is read.

## Recommendation: A

- It is the OpenTelemetry GenAI convention, which says `gen_ai.usage.input_tokens` "SHOULD
  include all types of input tokens, including cached tokens", and that the cache-read and
  cache-creation counts "SHOULD be included in" it. Spans (Layer 8) then map field for field.
- Most providers already report this shape, so most parsers just copy numbers. Only
  Anthropic's needs an addition, and that happens once, at the boundary.
- "How big was the prompt" is a single field. That is the number context management
  (Layer 4) needs.
- B makes every reader remember to add three numbers, and one reader that forgets will
  undercount the bill.
- C was rejected because it keeps provider formats in the durable log forever and moves
  normalisation into every reader.

Two pricing rules follow from A:

1. A cache read with no `cache_read` price is billed at the input price. No provider
   charges more for a cache read than for a fresh token, so this can only overcount. For a
   budget, overcounting is the safe direction.
2. A cache write with no `cache_write` price makes the call's cost **unknown**. A write can
   cost more than a fresh token, so any default could undercount. With a budget set, an
   unknown cost stops the run with `ERROR`, a rule that already exists.

**Not included: a separate count for 1-hour writes.** A native adapter places the cache
breakpoints itself, so one agent uses one TTL, and `cache_write` is set to that TTL's price.
If a caller ever mixes TTLs in one request, add a `cache_write_1h_tokens` field. Adding a
field is a compatible change; changing what a field means is not.

## Decision (owner)

> Accept A. (owner, 2026-12-24)

## Consequences

- `Usage(input_tokens, output_tokens, cache_read_tokens, cache_write_tokens)` holds the
  rule `cache_read_tokens + cache_write_tokens <= input_tokens`.
- `Price(input, output, cache_read=None, cache_write=None)`. `Price.cost()` returns `None`
  when it cannot price a call.
- `cached_input_tokens` and `cached_input` are renamed, and the v1 log schema changes in
  place. That is free now because nothing has been released. After a release, the same
  change would need schema v2.
- Some gateways forward Anthropic's exclusive numbers under OpenAI field names. When a
  response's cache counts are larger than its prompt count, the parser reads the prompt
  count as the uncached part. That is the only reading that adds up, and it is the one that
  counts more money, not less.
- Gemini's OpenAI-compatible usage leaves thinking tokens out of `completion_tokens` but
  counts them in `total_tokens`, and bills them as output. When `total_tokens` is larger
  than prompt plus completion, the parser adds the difference to `output_tokens`; a smaller
  total (an exclusive gateway's) changes nothing.
- Claude through its OpenAI-compatible endpoint gets no prompt caching, because the
  endpoint does not support it. Saving money with Claude's cache needs the native adapter,
  AnthropicProvider (`pip install 'meshloop[anthropic]'`), built on the official
  `anthropic` SDK as an optional extra.

## Amendment, 2026-12-27: prices with steps, and what each model cost

Each choice here is a default taken 2026-12-27, owner to confirm. No field changes its meaning, and
a price without `tiers` computes what it did.

**Prices with steps (C-5).** Claude Haiku 5.5 has two rate cards, chosen by prompt length: $0.10 input
and $0.50 output per million tokens for a prompt of 100,000 tokens or fewer, and $0.50 and $2.50
above. With one flat price, a budget at the lower card let a run spend five times as much as it said.

- `Price(tiers=(PriceTier(above_input_tokens=..., input=..., output=..., ...), ...))`, in rising
  order. A tier starts above its number: a prompt of exactly 100,000 tokens is on the lower card.
- The whole prompt picks the card, cached tokens included, and the card holds for the whole call. The
  inclusive `input_tokens` (option A) is that number, so nothing else had to be stored.
- A reservation is the dearest call of up to that many prompt tokens. Were it only the card of the
  largest prompt, a card that gets cheaper above a step would reserve too little.
- Rule 2 above holds within each tier: a tier with no `cache_write` makes the cost of a write
  there unknown. It is never taken from the card below.
- *Rejected:* charging the known card when `prices=` gives a flat price. A price that changes under the
  user is a guess about their contract. The agent warns instead, before the first call when there is a
  budget.

**The price of a dated name (COST-N1).** A model name with a date on it is the model without one, for
a whole reply and for a part of one. Before, a part named `claude-haiku-5-5-20261101` had no price, the
call's cost was unknown, and a run with a budget ended in `error`. When several names in `prices=` are
the model that answered and their prices differ, the cost is unknown: neither one of them nor the sent
model's price is charged in its place.

**Cost per model (C-11).** `ModelResponded.cost_by_model` keeps what each model of a call used and cost.
Only the sum was kept, so after a fallback nobody could say which model the money went to. It is
written only for a call that says it was served in parts. The other way, computing it from today's
`prices=`, would change an old run's numbers when a price changes.

**Cache facts (C-1, C-12).** `ModelResponded.prefix_break` keeps which part of a request broke the
prefix. It is in the log because a warning does not outlive its process, and because the request before
is gone after a crash. The cache hit rate is not stored: it is a sum over what is.

Logs from before load and fold as they did. Every reply is recorded with the two new fields from now
on (null and an empty list, most of the time), so an older meshloop refuses a new log, as with every
new field.

## Amendment, 2026-12-27: what bounds a budget besides a model call

Each choice here is a default taken 2026-12-27, owner to confirm. DESIGN.md
([Budget, reservations and crashes](../DESIGN.md#budget-reservations-and-crashes)) has the rules; this
says why they are so.

**A report is written when it is made (COST-N2).** The log had what a tool spent only with the tool's
result, so a kill in the middle lost it. `report_cost` now returns once the log holds the amount. The
price is one write per report, which holds up a sync tool's thread, for 5 seconds at most.
*Rejected:* writing it in the background only. That is quicker, and leaves a shorter gap of the same
kind.

**The most a call can cost is the tool's to say (HL-8).** `max_cost_usd` does for a tool call what a
reservation does for a model call. A call that was cut off counts for its most, though it may have cost
less: a budget that is a little too careful can be raised, and money that nobody counted cannot be
found again. For a side effect the amount is in `tool_started`, so that no crash can fall between the
two; a read-only call has no such record, so it gets `tool_reserved`.
*Rejected:* making the cost unknown after a crash in any tool. meshloop cannot tell which tools are
paid, and every run with a budget would then end with `error` after a crash.

**Agents side by side share (COST-N4).** Each gets an equal part of what is left and starts no model
call, and no tool with a `max_cost_usd`, that could pass it. One that stops there goes on once the
others are done, alone, with all that is left. What an agent that waits for a person has left of its
share stays its own (`holds_usd`): the person may go on with its run while the parent goes on with
another, and the same money would be spent twice. So nothing else of the reply goes on until that
agent is done, and paid tools of the reply that say their most run before the agents, not beside them.
The price is waiting. *Rejected:* letting the others go on with what the waiting one does not hold.
Each of them may then pass that by its last call, so the overrun grew with their number (8.4 calls
with eight of them).
*Rejected:* one purse that every agent looks into before each call. It needs a record in the caller's
log for each call of each agent, and those runs may be in other processes. Also rejected: running
agents one at a time whenever there is a budget, which is slow when there is plenty.

**An agent that its caller's money stopped is not over.** It waits for more, so what it did is not paid
for twice. Only its caller can give it more once it has ended: the caller's model has read how it
ended.

**A memory backend's own model calls (COST-N3).** `Episode.cost_usd` says what a write cost, or None.
Graphiti counts tokens and knows no price, so `GraphitiMemory` needs `price=`. Without it the cost is
unknown, and a run with a budget ends, as it does with a model whose cost nobody knows. To count
nothing would make the budget wrong without a word.

## Non-goals

### A budget across runs

A limit per user, per day or per team needs to know whose run it is, when the count starts again, and
what happens at the limit. The application knows these; an SDK would have to grow accounts to learn
them. `budget_usd` bounds one run.

*Instead:* set a run's `budget_usd` aside in your own database before it starts, and put
`result.cost_usd` in its place when it is over.
[examples/budget_across_runs.py](../examples/budget_across_runs.py) does it in one SQLite table, and its
test starts many runs at once against one allowance. For a team that wants no code, a gateway in front
of the model (LiteLLM, OpenRouter) has limits per key.

### A built-in price table

Prices change without a release of meshloop, differ by contract, region and batch, and a stale number
makes a budget wrong without a word. So meshloop carries none. The one step it knows (Haiku 5.5's) is
used to warn, never to charge.

*Instead:* pass `prices=` from a file you own and date, or use a provider that reports each reply's cost
(`reports_cost`): then no price is needed. A model with no price and no reported cost is refused at
the start when there is a budget.

### A semantic cache

It gives one question's answer to another that looks like it. For an agent, that is a wrong answer
that nothing notices: "refund order 41" is very near "refund order 42". It can also carry one user's
data to another, and a cached answer did none of the side effects it speaks of.

*Instead:* the provider's prompt cache already makes the repeated part of a prompt cheap, with no such
risk, and `cache_hit_rate` shows it at work. For the same question asked twice, open the finished run
again: its answer comes from the log, and no model is called. `question_id` in
[examples/budget_across_runs.py](../examples/budget_across_runs.py) makes the run id from the user, the
question, the day and what the agent asks the model with: its configuration, `temperature`,
`reasoning_effort` and `max_output_tokens`.
