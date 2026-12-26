# Changelog

What changed for someone who uses meshloop, newest first. Until the first release, every
change is listed under "Unreleased".

## Unreleased

### Added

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
