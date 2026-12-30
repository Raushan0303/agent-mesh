# 0006: Long-term memory: what an agent recalls, where it enters the prompt, how it is recorded

- Status: proposed
- Date: 2026-12-24 (revised 2026-12-25, after the first review, and again on the fixed
  base of ADR 0007: option 6, and the notes marked "fixed base")
- Code: `src/meshloop/memory/`, tests in `tests/sdk/test_memory.py`

## Context

An agent that carries every earlier conversation in its prompt pays for all of it on every
call, and the bill grows with the history. Layer 4 (context) should let an agent recall the
few facts a task needs instead. Graphiti (getzep/graphiti) is the first real backend: a
temporal knowledge graph that turns episodes into facts and dates each one.

Four rules from `DESIGN.md` constrain the design:

1. **The log is the truth.** A resumed or replayed run must send the same prompt as the run
   that never stopped. Memory changes between calls, so recalled text may reach the model
   only through an event in the run's log, never by being fetched again.
2. **The prompt cache needs an exact prefix.** The system prompt and the tools come first and
   never change during a run; messages are only appended. Recalled text must not move them.
3. **Every side effect is recorded, and a cut-off one is never repeated blindly.** A memory
   write is a side effect.
4. **A run ends in a StopReason, never in an exception.** Exceptions are for misuse and bugs,
   so memory being down must not make a run raise.

### What graphiti-core 1.0.1 offers (read from the installed package, December 2026)

| Topic | Finding |
|---|---|
| Construction | `Graphiti(graph_driver, *, llm_runtime=..., embedder=..., cross_encoder=..., store_raw_episode_content=True)`. The 1.0 release replaced `llm_client=` with `LLMRuntime`. The constructor opens no connection. |
| Writing | `add_episode(name, episode_body, source_description, reference_time, source=EpisodeType.message, uuid=None, previous_episode_uuids=None, ..., *, group_id)`. `uuid=` does not name a new episode: it extracts an episode that is already stored, from its stored content, and raises `NodeNotFoundError` for an unknown one. Graphiti asks that a group's episodes be added one at a time. |
| Raw text | With `store_raw_episode_content=False` (a documented privacy option), Graphiti blanks an episode's `content` once its facts are extracted (`_process_episode_data`). So the stored text cannot identify an episode later. |
| Metadata | `nodes.episode.update(uuid, *, group_id, metadata)` replaces the whole `episode_metadata`; every 1.0.1 driver stores it and reads it back. |
| Reading | `search(query, *, group_ids, scope=edges, limit=10, search_filters=None, ...)` returns `SearchResults` with `edges` (`EntityEdge`: `fact`, `valid_at`, `invalid_at`, `expired_at`, `episodes`, `group_id`) and `edge_reranker_scores`. The default fuses BM25 and cosine similarity by reciprocal rank, so each search embeds its query: one call to the embedding model (`search/search.py`), and no LLM or reranker call. `SearchFilters` can filter on the dates. |
| Graph databases | Neo4j 5.26, FalkorDB, Amazon Neptune, and **Relate**, an embedded graph (`graphiti-core[relate]`, native wheel, no server). FalkorDB Lite also runs embedded, on Python 3.12+. **Kuzu** was deprecated in 0.29 (upstream unmaintained) and is not in 1.0.1. |
| Model clients | `OpenAIGenericClient(LLMConfig(base_url=...))` speaks Chat Completions; `OpenAIEmbedder(OpenAIEmbedderConfig(base_url=...))` and `OpenAIRerankerClient(config=...)` take a `base_url` too. So every model call can go through InferRoute. The reranker needs `logprobs`; the default search never calls it. |
| Groups | Every call takes a required group id, `^[A-Za-z0-9_-]+$`. On Neo4j and Relate it is a property filter; on FalkorDB each group is its own graph. |
| MCP server | `mcp_server/` exposes `add_memory`, `search_memory_facts`, `search_nodes`, `get_episodes`, `delete_episode` and more over HTTP or stdio. Its README calls it a reference implementation with no authentication. |
| Telemetry | graphiti-core sends anonymous usage events to PostHog unless `GRAPHITI_TELEMETRY_ENABLED=false` (off under pytest). |

## Options

### 1. Where recalled facts enter the prompt

What the model reads, in order, and what may change:

```
 request, in reading order                        changes between runs?   changes within a run?
 system prompt                                    no                      no
 tool definitions (memory_search, ...)            no                      no
 user: <memory> facts </memory> + question        yes (per run)           no (it is recorded)
 assistant replies, tool results ...              yes                     appended only
```

**A. In the system prompt.** The facts would change the very first bytes of every run, so
the provider could reuse nothing across runs, not even the tool definitions behind them. The
system prompt is also part of the agent's fingerprint, so every run would need its own
`Agent`. Rejected.

**B. In the first user message, before the question (chosen for context).** A memory block
opens the run's input. The system prompt and tools stay byte-identical for every run of the
agent (a test checks the fingerprint and the prefix hash), and within the run everything is
appended. The block is part of `run_started.input`, so the log holds exactly what the model
was told, and continuing a run never recalls again. The costs: the stored input is no longer
the user's literal text (`split_input` recovers it exactly, for any question and any fact),
and the facts sit in the user's turn, so they are labelled as data, one fact per line, with
memory tags defused, so a stored fact cannot close the block and pose as the question.

**C. A made-up first turn.** A provider wrapper could answer the first call itself with a
`memory_search` call, so the facts would arrive as a tool result. Rejected: the log would
then hold a `model_responded` event that no model produced, the recall would use up one of
`max_turns`, and every per-call metric (latency, tokens per call) would be skewed.

**D. A new core event, `context_added`, that the fold turns into a message.** The cleanest
record: the user's text stays as typed and the recall has its own event. It changes the log
schema, `state.py` and `agent.py`, which are outside this module, so it is left as a
follow-up (see Limits).

**E. Recall again before every model call.** Always fresh, but each call would differ from
the one before in the middle, so every call would break the cache. Rejected.

**F. Only as tools (offered alongside B).** `memory_search` results are `tool_finished`
events, appended after the call: cache-safe and recorded by construction. The model decides
when to search and writes its own query, which costs an extra model call per lookup, and a
model may not search when it should.

### 2. How to use Graphiti

**In-process adapter on graphiti-core (chosen).** `GraphitiMemory(graphiti)` takes a
`Graphiti` the application builds, so the application picks the graph database and the
model clients, and the adapter depends on six methods only (`add_episode`, `search`,
`retrieve_episodes`, and `get_by_uuid`, `save`, `update` on `nodes.episode`). graphiti-core is
imported when a `GraphitiMemory` is made; without it that is a `ConfigError` that says how to
install it, both through the extra (`pip install "meshloop[graphiti]"`) and as the plain
requirement (`pip install "graphiti-core>=1.0.1,<2"`), which works even where the extra is not
declared.

**Graphiti's MCP server, as meshloop tools.** No Python dependency, but the server is a
reference implementation without authentication, its tools take the group id as an
argument the model fills in, its `add_memory` queues the episode and returns before
extraction (no way to know a write landed), and it is one more process to run.

**Zep Cloud.** Managed, but a vendor account and the data leave the machine. Out of scope.

### 3. What a write promises

**At least once.** Call `add_episode` and hope. A retry after a crash stores a second
episode; Graphiti's model-based dedupe usually merges the repeated facts, but nothing
guarantees it, and `memory_add` could not be marked idempotent, so every cut-off write would
pause the run for a person.

**A keyed write in three steps (chosen).** The episode's uuid is `uuid5` of the group and the
key. Save the episode marked `pending`, call `add_episode(uuid=...)` to extract that very
episode, then mark it `done`. A repeat finds the uuid: `done` returns `created=False`;
`pending` (a crash or a timeout cut the first try off) is extracted again. One episode per
key, extracted at least once. This is what lets `memory_add` be `idempotent=True`: a cut-off
call runs again with the same key, as DESIGN.md's side-effect rules allow.

Four details make the promise hold in practice:

- **A repeat is recognised by a digest, not by the stored text.** The first version compared
  the stored `content` with the new text, and Graphiti built with
  `store_raw_episode_content=False` blanks that content: every repeat raised `ValueError`, so
  a `memory_add` resumed after a crash told the model it had failed, and `remember_run` on the
  same run twice raised. Now the episode is saved with `meshloop_digest` in its
  `episode_metadata`: HMAC-SHA256 of the text, keyed by the write's key, written again by the
  done mark (Graphiti's update replaces the whole metadata). The key lives in the run's log, so
  the graph alone cannot confirm a guess of a blanked text. An episode written without a
  digest falls back to comparing its content.
- **A keyed write outlives its caller.** A turn's `memory_add` calls run at once, and a
  group's episodes are extracted one at a time, so the k-th call waits for k-1 extractions
  inside its own deadline. In the first version a call cut off by its deadline cancelled its
  extraction and the retry started it over, so queued writes were paid for again and again,
  and with four 70-second extractions the default 120-second deadline paused a healthy run.
  Now a keyed write runs in a task of its own behind `asyncio.shield`: a cut-off or cancelled
  caller leaves it running in its place in the queue, and the retry (same key) waits for that
  same task (`created=False`). Each extraction runs once. A write without a key has nothing
  that could join it, so it still stops with its caller.
- **No write holds its group for ever.** A write that nobody stops would hold its group's
  lock until a stuck model or database call returned, if ever. So once it holds the lock, a
  write has `write_timeout_s` (default 600 s) to finish; then it is stopped, raises
  `MemoryBackendError`, and leaves its episode `pending` for a repeat of its key.
- **A done mark that fails does not undo the write.** The facts are in the graph by then. The
  mark is tried twice (it is idempotent); if both fail, the write still reports success and a
  warning says the episode stays `pending`. The first version reported "the fact may not have
  been saved", so a model saved it again under a new key: two episodes, duplicate facts.

### 4. Who chooses the group

**A `group` argument in the tool schema.** Rejected: the model, or a prompt injected into a
tool result, could read and write any tenant's memory.

**The application binds it (chosen).** `memory_tools(memory, group="acme")`, or a function of
the call's `ToolContext` (sync or async) for one agent that serves many users. The schema
carries no group, so every tenant's agent has the same fingerprint and shares the cached
system prompt and tools. As defence in depth, a fact whose group is not the one asked for is
dropped before it reaches a prompt, whatever the backend returned. A resolver that fails or
returns an invalid id is a tool error that names neither its value nor its error's text,
since a resolver maps runs to people.

### 5. When memory is down or slow

Graphiti depends on a graph database, an embedding model and an LLM; any of them can fail or
hang.

**A. Raise (the first version of context mode).** `MemoryContext.arun` raised
`MemoryBackendError`, so while memory was down every run raised before it started, and a
recall that hung kept the caller waiting, `cancel` included. That breaks rule 4. Rejected as
the default; kept as `strict=True` for callers who would rather not answer without memory.

**B. Start the run with an empty block.** The model would read "Nothing in memory matched"
and conclude that nothing is known, and the log would record that as fact. Rejected.

**C. Start the run with a recorded "unavailable" block (chosen).** The block says "Memory was
unavailable when this run started, so nothing was recalled." It is part of
`run_started.input`, so a resume sends the same bytes, and the model knows to be careful. A
warning names the failure by its type. `recall_timeout_s` (default 30 s) bounds the wait;
`cancel`, set during the recall, stops the wait at once and the run ends cancelled before its
first step. The query is cut to its first 1,000 characters, as `memory_search`'s is, since an
embedding model has an input limit.

The tools already degraded: a `memory_search` or `memory_add` whose backend raises is a tool
error and the run goes on. They now do so for every exception, not only `MemoryBackendError`:
memory is a public extension point, and a third-party backend that lets its driver's error
through would otherwise put the error's text (a connection string, a key) in the log and the
next prompt. The model and the logs read only the operation and the error's type. A backend
that hangs is cut off by the call's deadline instead, and the agent's rule for cut-off calls
decides: a search is read-only, so the model reads a timeout and the run goes on; a write is
section 6's case.

### 6. What a `memory_add` whose backend failed tells the run (fixed base)

The fix round (ADR 0007) made `OutcomeUnknown` public and gave `ToolContext` an `attempt`, so
a tool can now say "this may have happened" itself, and know how often it was started.

**A. Raise `OutcomeUnknown`.** The agent would start the call again under the same key, which
is safe because the write is keyed, up to `IDEMPOTENT_ATTEMPTS` (3) starts, and then pause
the run for a person (`outcome_unknown`). While memory is down, every run that saves a fact
would stop and wait for a person: memory down would mean the run down (rule 4). Rejected.

**B. A failure the model reads (chosen, as before).** `ToolFailure`: what failed, its type,
"The fact may not have been saved", "carry on without it". The run goes on. The failure is
raised with `final=True`, so it is never read as an unknown outcome, on a later attempt either
(ADR 0007 J, as changed on 2026-12-27). The price: if the
model saves the fact again, that is a new call with a new key, so a first write that landed
after all leaves the fact stored twice (Graphiti usually merges repeated facts; the
reference backend keeps both).

B covers a backend that raises within `add_timeout_s`. A write that hangs past it never
reaches the tool's `except`: the agent cuts the call off, and a cut-off side effect has an
unknown outcome (ADR 0007 J), because the write may still land. So the call runs again under
the same key (the retry waits for that same write), and after `IDEMPOTENT_ATTEMPTS` (3)
starts, or at once on a backend that is not idempotent, the run pauses (`outcome_unknown`). A
store that hangs on every write therefore pauses each run that saves a fact, after about
three times `add_timeout_s` plus the back-off (see Limits). A test pins this.

**C. Both, by attempt (for the owner to decide; not built).** `OutcomeUnknown` while
`ctx.attempt < IDEMPOTENT_ATTEMPTS`, so a passing failure is retried under the same key
inside the run, and B's failure on the last start, so a backend that raises never pauses a
run. It would make `IDEMPOTENT_ATTEMPTS` part of the tool contract (today it is a constant of
`meshloop.agent`), and the agent's waits between starts (0.25 to 1 s, TOOLS-18) are short
next to an outage, so it mostly helps with blips. As written it leaves a hang to the agent's
deadline, so a store that hangs still pauses runs; to cover that too, `memory_add` would need
a deadline of its own, inside `add_timeout_s`, on its last start.

## Recommendation

1B and 1F together, 2 in process, 3 keyed, 4 bound by the application, 5C:

- `Memory` protocol: `remember(episode, *, group, at, source, key=None) -> Episode` and
  `recall(query, *, group, limit=5) -> Sequence[Fact]`, plus `idempotent`. Facts carry
  `valid_at` and `invalid_at` in UTC. Both methods must be coroutine functions; an object
  whose methods are not is a `ConfigError` when it is plugged in.
- `InMemoryMemory`: the reference. One fact per episode, BM25 over words, deterministic.
- `GraphitiMemory`: the keyed three-step write with a digest; a keyed write in its own task;
  writes to one group one at a time, with locks that belong to the `Graphiti` object (shared
  by every adapter over it in the process); `write_timeout_s` per write.
- `memory_tools`: `memory_search` (read-only, its output cap sized for its longest result)
  and `memory_add` (a side effect, idempotent when the backend is, optionally behind
  approval, at most 1,000 characters: what a reader shows of one fact). Schemas are written
  by hand, so the bytes, and the fingerprint, do not depend on the pydantic version; a test
  pins them byte for byte. Fixed base: both tools pass their flags to `Tool.__init__`, so
  they are fixed when the tool is made (assigning one later raises `AttributeError`). A
  failed `memory_add` is option 6B.
- `MemoryContext`: recall once when a run starts, with a deadline, put the block in the
  input; degrade to the unavailable block (or raise with `strict=True`); never recall when a
  run is continued. Fixed base (ruling C-9): `MemoryContext.arun` takes every parameter
  `Agent.arun` takes, with the same kind, default and annotation, and hands each one on. A
  test compares the two signatures, so a keyword added to `Agent.arun` fails the memory
  tests until `MemoryContext` takes it too, and two tests check that every keyword arrives.
  A run that an outage left open (`provider_unavailable`, not final) is continued like any
  other, without a second recall. The other way, where `MemoryContext` only builds the input
  (`compose`) and the caller runs `Agent.arun` itself, is not taken now.
- `remember_run`: after a run ends with an answer, store its question (cut to 500
  characters) and answer as one episode, sourced to `meshloop:run/<id>`, dated when the run
  finished, keyed by run id and nonce. Only `answer` is learned: a pause, `error`,
  `refused`, and a run still open (`provider_unavailable`) store nothing; a structured
  answer (`output_type`) is stored as the text the model wrote. Fixed base: it reads the run
  with `Agent.aget` instead of repeating its checks, so it refuses exactly the logs the
  agent refuses, with the same `LogError`, whatever journal handed them over (an open log of
  another run included), and a check the agent adds later applies to it unchanged. Only the
  records carry times, so it reads them once more for the finish time; a log that changed
  between the two reads (longer, another last record, or empty) lends the episode no time
  (it is dated now). A read that fails raises, and nothing is stored: a time made up then
  would stay, because a repeat of the key changes nothing.

## The cache trade-off, in numbers

Both modes keep the prefix: zero prefix breaks in every test that checks. They differ in
what they pay:

- **Context** pays for the facts on the first call of every run, fresh, whether or not the
  model needs them, and then reads them from the cache on later calls. No extra model call.
- **Tools** sends no facts until the model asks; the facts then sit at the end of the prompt,
  where they are fresh once and cached after. It costs one more model call per search, with
  its own output tokens, and it trusts the model to search.

Putting the facts before the question has two further reasons: Anthropic's long-context
guidance puts documents first and the question last, and two runs of one user that recall the
same facts can then share a cached prefix that runs through the facts, which the question
first would never allow.

Measured on a scripted task (`test_recall_sends_far_fewer_tokens_than_the_full_history` and
`test_recall_stays_flat_while_the_full_history_grows`, which print the table under `pytest -s`;
the numbers below are from the run of 2026-12-26): a support agent has had N earlier
conversations with one customer, each a real meshloop run (question, account lookup returning
a JSON record, answer). Three of them hold what today's question needs. Today's task is the
same in every mode: create the shipment, then answer. Two baselines carry the past in the
input: the full transcripts, tool records included, and every past question and answer alone
(the very episodes `remember_run` stored, which recall draws from). The second baseline
separates what recall saves from what leaving out the tool records saves. Tokens are UTF-8
bytes / 4 over the exact bytes of each request (`prompt.render`); fresh tokens are those a
call adds after the previous call's bytes, which is what a perfect prefix cache would still
compute.

| Past sessions | Mode | Model calls | Tokens sent | Fresh tokens | Sent vs full history | Sent vs all Q+A |
|---|---|---|---|---|---|---|
| 40 | full history in the input | 2 | 17,181 | 8,632 | 1x | 5.0x more |
| 40 | all Q+A in the input | 2 | 3,406 | 1,745 | 5.0x fewer | 1x |
| 40 | recall, context (5 facts) | 2 | 966 | 525 | 17.8x fewer | 3.5x fewer |
| 40 | recall, tools (one search) | 3 | 1,647 | 716 | 10.4x fewer | 2.1x fewer |
| 400 | full history in the input | 2 | 167,706 | 83,895 | 1x | 5.7x more |
| 400 | all Q+A in the input | 2 | 29,649 | 14,866 | 5.7x fewer | 1x |
| 400 | recall, context (5 facts) | 2 | 966 | 525 | 174x fewer | 31x fewer |
| 400 | recall, tools (one search) | 3 | 1,644 | 715 | 102x fewer | 18x fewer |

The headline, stated against both baselines: at 40 sessions recall sends 3.5x fewer tokens
than every past question and answer, and 17.8x fewer than the full transcripts; at 400
sessions, 31x and 174x. At 40 sessions most of the 17.8x (5.0x of it) comes from leaving out
the tool records, which any summary of the past would also do. Recall's own share grows with
the history, because the past grows and the five recalled facts do not. In every row the
three facts the answer needs are in the prompt (the test fails otherwise). Prompt caching
does not close the gap: the first call of every run pays whatever the input carries, fresh
(1,736 tokens for all Q+A at 40 sessions, 8,623 for the full history, against 516).

What the numbers do not say: the reference backend recalls whole episodes (question and
answer); Graphiti recalls extracted facts, which are shorter but cost model calls at write
time, and were not measured here. The estimate is bytes / 4, not a tokenizer. The task is
scripted, so this measures what the prompt holds, not answer quality.

## Decision (owner)

> Pending. A record without this line is a proposal (see `adr/README.md`).

## Consequences

- meshloop's core dependencies stay httpx and pydantic. `meshloop.memory` imports without
  graphiti-core; the extra is `graphiti = ["graphiti-core>=1.0.1,<2"]`, which must land in
  `pyproject.toml` in the same merge as the module (the install hint names it, and a test fails
  when the extra is missing or pins a range other than the hint's plain requirement). Installing
  it raises the floor to what graphiti-core needs (pydantic 2.11.5, httpx 0.28.1) and brings
  its own dependencies: neo4j, numpy, openai, posthog (the telemetry), tenacity and
  python-dotenv. The embedded graph is one more: `graphiti-core[relate]` pins
  `relate-db==1.0.1`, a native abi3 wheel for Linux, macOS and Windows.
- The tests run everywhere: where graphiti-core is missing (CI installs only the core), a
  stand-in with graphiti-core's three names and a fake client with its signatures play
  Graphiti, including its option to keep no raw text; where `graphiti-core[relate]` is
  installed, five more tests run the adapter against the real library on an in-memory Relate
  graph, with no server, network or model, two of them with `store_raw_episode_content=False`,
  and two run `examples/memory_graphiti.py`. A CI job that installs the extra (`memory-graphiti`)
  runs them, and runs the example as a script with `--offline`: stand-ins for Graphiti's three
  clients (a model that finds nothing, an embedder that hashes text, a reranker that keeps the
  order) and FakeLLM for the agent let every step of it run with no network and no key, and
  it turns graphiti-core's telemetry off.
- `run_started.input` of a context run holds the memory block, or the unavailable block. Code
  that shows "what the user asked" uses `split_input(input)[1]`.
- The tool schemas are pinned byte for byte by a test. Changing a description changes the
  fingerprint of every agent with memory tools, and runs paused or crashed under the old one
  can then no longer be resumed (`ReplayError`).
- Errors: bad arguments are `TypeError` or `ValueError` before anything is stored; bad
  settings, a backend whose methods are not async included, are `ConfigError` when the object
  is made; a store failure is `MemoryBackendError`, whose message names the step and the
  error's type and never its text, because database and model errors quote connection strings
  and keys. The agent integrations rely on no backend for that: whatever a backend raises,
  the model and the logs read the operation and the error's type. Context mode raises
  `MemoryBackendError` only with `strict=True`. Fixed base: `MemoryBackendError`, a
  `MeshloopError`, moves to `meshloop.errors` with every other meshloop error when this
  module merges (M4); `meshloop.memory` and `meshloop.memory.base` re-export it, so existing
  imports keep working. It is not in the top-level `meshloop` namespace, since no core module
  raises it.
- A write's own model calls count in the run that asked for it (COST-N3, 2026-12-27; default taken,
  owner to confirm): `Episode.cost_usd`, `MemoryBackendError.cost_usd`, and
  `GraphitiMemory(price=Price(...))`, which prices the tokens that Graphiti's own counter saw during
  the write. Without `price=` the cost is unknown, and a run with a budget ends with `error` after
  its first save. A backend that spends nothing, such as `InMemoryMemory`, says nothing: 0 is the
  default.

## Limits (not handled yet)

- **Embeddings, rerankers and searches are not counted.** Graphiti's counter sees its model calls and
  not those, so what a write and a recall spend on them is in no budget.
- **Words, not meaning, in the reference.** `InMemoryMemory` has no stemming ("ship" does not
  find "shipping") and an English stop-word list. Semantic recall is Graphiti's job.
- **Stale facts come last, and are still there.** A fact that a newer episode invalidated has
  nearly the words of the one that replaced it, so a search can rank it first. Recall puts the
  facts still true first and the old ones after them, dated ("[2026-01-10 to 2026-06-02]"), so
  an old one takes a slot only when no current one wants it (2026-12-27). `GraphitiMemory` asks
  Graphiti for four times `limit` to find them: a current fact that more than three times
  `limit` old ones outrank is still missed. A filter in the search itself, through Graphiti's
  `SearchFilters`, would close that and is not built. A backend of your own that returns only
  its `limit` best gets its order corrected, and nothing it left out.
- **Writes are slow and in the loop.** `memory_add` waits for Graphiti's extraction, several
  model calls, tens of seconds. A call waits for its write for at most three starts of
  `add_timeout_s` (default 120 s) in all, the agent's limit for idempotent retries, so N
  writes queued in one turn, of E seconds each, need `add_timeout_s` of at least N x E / 3.
  Past that the run pauses for a person (`outcome_unknown`) although memory is healthy; the
  write itself still finishes, and a resumed run reports it saved. Between starts the agent
  now waits a little (0.25 to 0.5 s before the second, 0.5 to 1 s before the third, TOOLS-18),
  outside `add_timeout_s`. `remember_run` after the run keeps extraction off the critical
  path; a durable background queue is not built.
- **A store that hangs pauses runs.** A backend that raises never pauses a run (6B), but a
  write that hangs past `add_timeout_s` is a cut-off side effect: it runs again under its key
  and, after three starts, the run pauses for a person (`outcome_unknown`), about six minutes
  in with the defaults (at once on a backend that is not idempotent). While a store hangs on
  every write, each run that saves a fact stops that way. On `GraphitiMemory` a
  `write_timeout_s` below `add_timeout_s` ends a write that hangs once it has its group's
  turn as a `MemoryBackendError`, which is 6B's failure, so the run goes on; the price is
  that a slow but healthy write fails too, and a write still queued behind others can still
  be cut off. The default (10 minutes) outlasts the three starts, so a hang pauses. Option
  6C, extended to hangs, would end the pause.
- **A keyed write ignores its caller's cancellation.** It runs to the end, or to
  `write_timeout_s`, in its own task; only the event loop's shutdown stops it. A cancelled
  run's write may still land, which is what makes its retry safe.
- **Extraction is at least once.** A write cut off after its episode was saved is extracted
  again on retry; Graphiti usually merges the repeated facts, but that is a model's judgement.
  A write whose extraction failed part-way, or was stopped by `write_timeout_s`, and is never
  retried leaves a `pending` episode that may already hold some of its facts. A write whose
  done mark failed twice is reported as saved and also stays `pending`. Nothing sweeps
  pending episodes yet.
- **One writer per group per Graphiti object.** Writes to a group are serialized in one
  process for every `GraphitiMemory` over the same `Graphiti` object. Two `Graphiti` objects
  on one database, or two processes, are not coordinated (Graphiti wants sequential
  ingestion per group); a lease per group, as for runs, would fix it.
- **Memory can carry an injection.** A fact is labelled as data, in the context block and in
  every search result, and contained in its line, but its words still reach the model.
  `memory_add` lets a model write what later runs will read; `approve_writes=True` puts a
  person in front of it. Scanning writes and reads belongs to Layer 6.
- **No forgetting.** The protocol has no `forget(group)` or per-episode delete, which a
  right-to-erasure request needs. Graphiti has `delete_episode` and `delete_by_group_id`.
- **The recall is not its own event.** It lives inside `run_started.input`, with no record of
  which fact ids were recalled. Option 1D (a `context_added` event, a log schema change) would
  record ids and leave the user's text untouched.
- **A failed recall is not retried.** A run that started with the unavailable block keeps it
  on resume, since the block is recorded; the next run recalls again.
- **The query is the question.** Context mode searches with the run's input, cut to its first
  1,000 characters, unless `query=` is given; a long input makes a poor query, and there is no
  query rewriting.
- **Long episodes come back cut.** A reader shows at most 1,000 characters of a fact.
  `remember_run` cuts the question to 500 characters so the answer's start always comes
  back, but the end of a long answer does not.
- **A group resolver must be a pure function of the run.** A resumed run asks it again.
- **Data goes to the model gateway.** Graphiti sends every episode to the configured model for
  extraction, and every recall's query to the embedding model; graphiti-core sends usage
  telemetry unless `GRAPHITI_TELEMETRY_ENABLED=false` (the example sets it unless you did).
- **The integration test needs local services.** It runs against a real Neo4j and a model
  server when `MESHLOOP_TEST_NEO4J_URI` and friends are set, and is skipped otherwise; the
  tests' network guard allows loopback only, so both must run on this machine.
