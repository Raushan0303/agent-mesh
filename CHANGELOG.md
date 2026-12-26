# Changelog

What changed for someone who uses meshloop, newest first. Until the first release, every
change is listed under "Unreleased".

## Unreleased

### Added

- `meshloop.otel`: a trace keeps its root when the process that began the run is killed before its
  first spans go out. The process that goes on with the run sees in the log that a segment was cut
  off in the middle of work or of writing a pause, or ended at a provider outage, and sends the
  run span again: the same ids, time and attributes. A run that only paused never gets two; a
  backend may get one more equal copy for each process that takes the run over after a kill or an
  outage. A kill within the first seconds after a clean pause can still lose it (N3; ADR 0004).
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
- `meshloop.evals`: `Outcome.OUTAGE`. A trial whose run stopped at its own budget while its
  replies alone were under it (the provider's lost attempts, each charged at its reservation,
  spent the rest) is an outage, not a failure: in no rate, never reused, started over next time,
  and counted apart (`outages` on each case and the report, 0 in reports written before). The
  gate fails on outages as on errors (X1; ADR 0005, amendment X1). A report without outages
  leaves the counts out of its JSON, so an older meshloop still reads it as a baseline. Replies
  that cost exactly the budget spent it: that run is a failure, never an outage.
- `meshloop.evals`: the CI gate fails when one case's pass rate falls beyond its noise band (the
  larger of `max_drop` and 1.645 pooled standard errors of the case's two pass rates), and on a
  changed or removed case unless `Report.compare(accept=...)` or the CLI's `--accept FILE` names
  it. A case too thin for a band (one trial per report, the eval's default, or a baseline of one
  pass, or of two from four trials up, with the same number of trials in both) is held to `max_drop` alone, so a masked fall from pass to
  fail at one trial per case fails the gate, and so does 2 of 40 to 1 of 40 at `max_drop=0`: give
  such a case a `max_drop` that covers one trial. `Comparison` gains `bands`, `accepted` and `strict`. A suite that changes or drops a case now needs
  the case accepted once (E5; ADR 0005, amendment E5).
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
  much) (ADR 0009, sections 2.11 to 2.13). The agent does not use them yet: the steps that do
  come with the CORE train (L-C10 to L-C12).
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
  `maybe` or `yes` the call is never retried, even on a 502, 503 or 504: the `ProviderError`
  says the call may have been billed, is not retryable and counts the attempt as lost, so a
  call a provider already charged for is not paid again. With `no` the status's retry rule
  holds and the attempt is not counted as lost. A reply without the header keeps today's rule.
- CI pins every GitHub Action to a full commit SHA, with its version in a comment, and
  Dependabot (`.github/dependabot.yml`) proposes updates to the actions and the Python
  dependencies each week. `SECURITY.md` says how to report a vulnerability privately
  (SEC-9, SEC-11).
