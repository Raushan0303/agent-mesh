# Changelog

What changed for someone who uses meshloop, newest first. Until the first release, every
change is listed under "Unreleased".

## Unreleased

### Added

- Planted mutants (`scripts/mutants.py`): 105 small bugs under 44 claims, 2 to 5 each, and
  every one must make the claim's proof tests fail. Every guarantee of DESIGN.md's "Guarantees
  and their proofs" table (the headline claims) has its mutants, or a written reason why none
  can tell its tests apart (four claims). Each outcome is recorded in
  `scripts/mutant-outcomes.json`, and PROOFS.md's "Mutants" column is written from it as
  "killed k/n"; a claim with a mutant that survived, or was never run, reads "holds (weak)". A
  `mutants` workflow runs `mutants.py --check` nightly and on demand, and fails on a survivor
  or a record out of date; `tests/sdk/test_mutants.py` checks on every push that each mutant can
  still be planted and has a recorded outcome, and that every headline claim is covered. The
  runs found claims whose proof tests let a mutant live: the decision order (a loop before an
  approval; and three swaps that only other claims' tests caught), the run span (a span made
  under the caller's; a run span that says its trace id is random), and the cache-break count.
  Each was fixed with a new or newly marked proof test; all 105 are now killed. Each outcome is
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
  hangs from, so Langfuse can build the trace and LangSmith no longer drops its spans. Only
  the process that sees a run begin sends it (a hook made before the global tracer provider was
  set sends it too), and an export sends exactly one. Segments also
  carry their cost as `gen_ai.usage.cost` and `operation.cost`, so a backend's sum over a
  trace is `RunResult.cost_usd`. With a tracer that is not the OpenTelemetry SDK's, no run
  span is sent, as before. See [ADR 0004](adr/0004-opentelemetry.md).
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
