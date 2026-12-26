# Changelog

What changed for someone who uses meshloop, newest first. Until the first release, every
change is listed under "Unreleased".

## Unreleased

### Added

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
