# 0001: How a run counts tokens and money

- Status: accepted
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
