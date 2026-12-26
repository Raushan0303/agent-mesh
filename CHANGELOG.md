# Changelog

What changed for someone who uses meshloop, newest first. Until the first release, every
change is listed under "Unreleased".

## Unreleased

### Added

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
