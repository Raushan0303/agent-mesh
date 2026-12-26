# 0008: A Postgres journal with fenced leases and a tenant on every row

- Status: proposed
- Date: 2026-12-25

## Context

Distribution OS makes every Instagram post one meshloop run. It serves many clients, and
its workers run on more than one machine. Two things follow:

- **The log must live where every worker can reach it.** `JsonlJournal` and the SQLite
  journal (0003) keep the log in files on one machine. A worker on another machine cannot
  resume a run it cannot read.
- **One client must never see another client's runs.** Not through a bug in a query, and
  not through SQL typed by hand as the application's database role, unless that SQL
  holds the client's key (decision 5).

`PostgresJournal` (`src/meshloop/journal_postgres.py`) is the `Journal` protocol on
Postgres. It keeps the three promises of every journal: the write rule (the same event at a
taken seq is a harmless retry, anything else there, a gap or a negative seq is `LogError`),
an append is durable when it returns, and a log reads back exactly as it was written. On
top of that it needs:

1. a lease that works across machines, and that expires, so a dead or frozen worker does
   not hold a run for ever;
2. a fence, because an expiring lease alone is unsafe. ADR 0003 tells the story in full: a
   worker paused past its lease wakes up after another worker took the run, writes the same
   `tool_started` the new driver wrote (the journal takes it for a retry), and sends the
   email a second time. The fence makes every write of the old holder fail;
3. a tenant on every row, kept apart by the database itself.

It is imported as `from meshloop.journal_postgres import PostgresJournal, install,
new_tenant_key`, the way the SQLite journal is imported from `meshloop.journal_sqlite`.
The top-level `__all__` stays at its 62 names (ADR 0007). psycopg 3.3 or later is an
optional extra: `pip install "meshloop[postgres]"`.

**Revised after a review.** A skeptic's review of the first version tried to break it (its
probes are cited below as P01 to P21) and found twelve problems, the worst a forged
approval across clients. The fixes changed decisions 1, 3, 4, 5, 6, 8, 9 and 10; each
change says what the first version did, and why it changed.

**Revised again after a re-check.** A second review probed those fixes and found five new
problems (cited below as New 1 to New 5) and the rest of an old one (F3). The worst: a role
allowed to create objects in the journal's schema could act for any client without its
key. The fixes changed decisions 4, 5, 6, 8, 9 and 10; each change says what came before.

**Revised a third time, after a second check.** A third review probed the re-check's
fixes and found seven more problems and one likely one (cited below as NP-1 to NP-8). The
worst: an application's role that owned the journal's schema, or belonged without
inheriting to a role that could create objects there, passed the check on `CREATE` and
read another client's runs; and nothing read back the role's other rights, so a grant to
`PUBLIC` of `UPDATE` on `tenant_keys` let it set any client's key. The fixes changed
decisions 4, 5, 6 and 9; each change says what came before.

**Revised a fourth time, after a third check.** A fourth review probed the second check's
fixes, found that one of them (NP-8) did not hold, and found six more problems (cited below
as V1-1 to V1-6). The worst: the reach check let through an application's role that
belonged to `pg_execute_server_program`, which read every client's records straight out of
the records table's data file (V1-3). The fixes changed decisions 4, 5, 6 and 9; each
change says what came before. One problem is only written down here, since no layout of
the journal's own can fix it: any role that can connect may stall a table, or Postgres's
own catalogs, through the lock queue (V1-2, decision 5).

**Revised a fifth time, after a fourth check.** A fifth review probed the third check's
fixes and found two more problems and two inexact texts (cited below as V2-1 to V2-4). The
worst: a session of the application's role, with no tenant and no key, could make the
server write every client's key into its log, on every transaction, and every record
appended, through settings any role may give its own sessions (`debug_print_plan`, V2-2),
or put the key into the journal's own errors and logged warnings on demand
(`log_parameter_max_length_on_error`, V2-1). The fixes changed decisions 3, 5, 6 and 8;
each change says what came before.

**Revised a sixth time, after a fifth check.** A sixth review probed the fourth check's
fixes, found that they hold, and found one minor problem, two gaps and two inexact texts
(cited below as V3-1 to V3-5; the check's report calls them N1 to N5). The minor one: the
pins at connect dropped the startup options a libpq service file gave (V3-1). The fixes
changed decision 5; none of the five let a key or a record out.

**Revised a seventh time, after a sixth check.** A seventh review probed the fifth check's
fixes, found that they hold, and found one likely minor problem and two nits (cited below
as V4-1 to V4-3; the check's report calls them R1 to R3). The minor one: the rule that
keeps a role from passing its own failure off as a pooler's refusal (V3-2) gave no second
try to a refusal sent as an `ERROR`, so every connection failed behind such a pooler
(V4-1). The fixes changed decision 5 and the Postgres run of the conformance suite; none
of the three let a key or a record out.

## Decisions

Each one gives the choice, the options it beat, why, and what it costs.

### 1. A record is kept as its exact text, in a `text` column

**Choice.** `records(tenant, run_id, seq, record text, written_at)`. `record` holds the
JSON text `dump_record` made, byte for byte. `load` parses it with `events.load_record`,
as strictly as every log line. A record whose text would read back as a different record
is refused before anything is written: a time that is NaN or infinite (JSON has neither,
so `dump_record` writes null, which reads back as no time at all), or an integer of 5,000
digits (Python refuses to parse it).

**What "byte for byte" means.** A row reads back as the text it holds. So the golden v1
log, stored line by line as another writer stored it, comes back as its file, byte for
byte. A record that goes through `append()` is stored as `dump_record` writes it, and for
5 of the golden log's 10 lines that is other text: `dump_record` writes fields such as
`limits` that those lines leave out. Every journal does the same, and the records are
equal either way.

**Other options.** `jsonb` (queryable); `jsonb` plus a text copy.

**Why.** A replay must read back exactly what was written. jsonb keeps the meaning of a
JSON value, not its text: it respaces it, orders keys its own way, keeps only the last of
two equal keys, and refuses `\u0000`, which a record holds whenever a tool's output holds a
NUL byte. The test `test_jsonb_would_not_have_kept_the_text` shows both. A text copy next
to a jsonb column would mean two sources of truth.

**Cost.** No SQL over the events' fields. A reader that wants that can cast the text to
jsonb in its query (`record::jsonb ->> 'type'`), as long as it is only for reading.

### 2. The key is (tenant, run_id, seq)

**Choice.** The primary key is `(tenant, run_id, seq)`, with `seq >= 0`. A run is
identified by its tenant and its id.

**Why not (run_id, seq).** Two clients may well both have a run called `post-123`. With
`(run_id, seq)` as the key, the second client's first append would collide with a row it
is not allowed to see: either it fails, or, with `ON CONFLICT`, it learns that another
client has such a run. With the tenant in the key, each client has its own space of run
ids, and inside a tenant `(run_id, seq)` is the key, as asked.

**How gaps and duplicates are refused.** An append reads `max(seq) + 1` for its run in
the same transaction. A smaller seq is compared with the stored record (the same event is
a retry and changes nothing; another event is `LogError`); a larger one is a gap
(`LogError`). The insert is `ON CONFLICT DO NOTHING`, so when two writers race for one
seq, the primary key lets exactly one row in, and the other append finds it and compares.
`load` checks the order again (seq 0, 1, 2, ... with no hole, each record's own seq equal
to its row's), so a log edited by hand is `LogError`, never a wrong history.

### 3. One short transaction per operation, durable at COMMIT

**Choice.** Each `load`, `append`, lease take, renewal and release is one transaction:
`BEGIN ISOLATION LEVEL READ COMMITTED` (with `READ ONLY` for a load) and, in the same
message, the pins of what the server writes out about parameters (decision 5), then a
settings statement, the work, `COMMIT`. `append` returns after `COMMIT` returns.

**The isolation level is named.** The take and the append are written for READ
COMMITTED, where each statement sees what other transactions had committed when it
started: the second of two takers waits for the first, then finds the lease held; an
append that finds its seq taken compares with the stored record. Under REPEATABLE READ or
SERIALIZABLE, both raise a serialization failure instead, and under SERIALIZABLE appends
to unrelated runs failed too (the skeptic's P09 and P16, with the role's default set to
each). A role or a database may have either as its default, so every transaction names
its level, and `install()` sets it on its connection too.

**Nothing slow inside a transaction.** The database ends a journal transaction that sits
idle for `lock_timeout` (decision 4), so the journal does no slow work inside one. An
append checks that its record reads back before `BEGIN`. A retry compares the stored text
with its own first: the same text is the same record, with nothing to parse. A stored text
that differs (another writer's spacing, say) is parsed after `COMMIT`. The first version
parsed the stored record inside the transaction, and the server ended a retry of a 48 MB
record when `lock_timeout` was 0.2 s (P11).

**Durability.** Postgres returns from `COMMIT` once the commit is in its write-ahead log on
disk, as long as `synchronous_commit` is on (the default) and the server runs with
`fsync=on` (the default). A role or a server can turn `synchronous_commit` off; then a
commit returns before the disk write and a crash can lose it. So the journal's settings
statement turns it back on for its own transactions when it finds it off, and keeps every
other value (`local`, `remote_write`, `remote_apply`), since each of those waits for the
local disk too. `fsync=off` it cannot fix: never run a journal's database that way.

**A crash mid-append** leaves nothing: the transaction never committed, so the database
rolls it back. The tests kill a writer with `kill -9` after its row was inserted and before
its commit (a trigger holds it there), and kill writers at random moments: what is stored
is always a clean prefix holding every acknowledged append.

**A lost connection** in the middle of an append is `StorageError`, with the psycopg
error as its cause. The append may or may not have committed. Retrying the same append is
safe either way: a record that landed is recognised as a retry. A connection found dead at
`BEGIN`, before anything ran on it (a database restart, a proxy that closed an idle
connection), is replaced at once, once, without an error.

### 4. Leases on the database's clock, with epochs and a fence

**The table.** `leases(tenant, run_id, epoch, holder, expires_at)`, one row per run that was
ever leased or written without a lease. A row is never deleted. Epoch 0 means never taken.

**Taking a lease** is two statements in one transaction. The first makes the run's lease
row if it has none (epoch 0, held by nobody: `INSERT ... ON CONFLICT DO NOTHING`). The
second takes the lease if it is free (released, never taken, or `expires_at <= now()`):
`UPDATE leases SET epoch = epoch + 1, holder = ..., expires_at = now() + ttl WHERE ... AND
(holder IS NULL OR expires_at <= now()) RETURNING epoch`. If the lease is live, the update
changes nothing and `lease()` raises `RunBusyError` at once, naming the holder (`process
4242 on host-a`) and how long its lease runs.

The update skips a live lease without waiting for its row: the row, as the statement
finds it, already fails the `WHERE`, so it is never locked. That matters, because the
holder's appends keep the row locked until they commit (the fence, below). The first
version took the lease with one `INSERT ... ON CONFLICT DO UPDATE ... WHERE`, which locks
the existing row before it checks the `WHERE`: a `lease()` on a busy run waited for the
holder's append, up to `lock_timeout`, and then failed with `StorageError` (P17, P20).

Two takers can never both win: the second waits for the first's update, then finds the
lease held. A lease that is free by the clock but whose row stays locked for
`lock_timeout` (most likely by the last holder's append, still in flight) is
`RunBusyError` too; once that append has committed, the run can be taken. A take that
waited `lock_timeout` for a lock on a whole table instead (an `install()` that changes it,
or a lock request waiting its turn, decision 5) is `StorageError`, and says so: every run
waits the same, so the run is not busy, the database is. Until the third check, that too
was `RunBusyError`, blaming the run's row (V1-2). The take tells the two apart by which
of its statements waited: its first statement on the leases (the insert of the run's lease
row) waits for the table, or, when Postgres says where it waited ("while inserting index
tuple ..."), for another transaction's change to that very row; its later statements
already hold their lock on the table, so a wait there is for the row, whether Postgres
says so or not (it does not when a take waits behind another take for the row). Each case
has a test.

**The clock is the database's.** Every decision about expiry compares with Postgres's
`now()`, inside the statement. A worker's own clock is never read, so a laptop whose clock
is a day ahead cannot steal a run (`test_leases_keep_the_databases_time_not_the_callers`).

**Renewal.** While the `lease()` block runs, a background task renews the lease every
`renew_every` seconds (default `lease_ttl / 3`; `lease_ttl` defaults to 30 s), on a
connection of its own (decision 8), so a renewal never waits behind the journal's loads
and appends. A renewal only extends a lease that is still this holder's at this epoch; one
that was taken over is left alone, logged, and not renewed again. Nor does a renewal wait
for its row: when another transaction holds it locked (this journal's own append, whose
fence keeps it locked until it commits, or any session's `SELECT ... FOR UPDATE`), the
renewal skips it (`FOR NO KEY UPDATE SKIP LOCKED`) and changes nothing (decision 8 says
why). Such a renewal is "busy", never "lost": the lease is still this holder's, and the
journal keeps renewing it. It is tried again within 50 ms: the lock is most often this
journal's own append to the run, held for a few milliseconds, and when appends to one run
follow one another closely, a try only every tenth of `renew_every` (1 s by default) could
find the row locked each time. Each try that finds the row locked again waits twice as
long as the one before, up to that tenth: a row kept locked for long (a takeover in
progress, another session's `FOR UPDATE`) then costs about `10 / renew_every` tries a
second, once a second at the default `renew_every` of 10 s. Below a `renew_every` of 0.5 s
that tenth is itself under 50 ms, so there is nothing to back off from, and every try
comes a tenth of `renew_every` after the last: a lease that short must be tried that often
to be kept, and a floor on the wait would eat into its margin instead. Before the second
check, every try came 50 ms after the last, and the second check measured one journal
running about 520 renewal transactions a second while 19 rows were held for 2.5 s (NP-7),
but at a `renew_every` of 0.3 s, where the backoff changes nothing: the third check
measured 510 a second there again, and saw the tries back off as meant at a `renew_every`
of 2 s. Until the third check this paragraph said the backoff fixed that case (V1-6). A
renewal that failed is tried again after a tenth of `renew_every`, and a row kept locked
for more than half of `lease_ttl` is logged as a warning. A test holds a lease's own row
`FOR SHARE` until a renewal has found it locked: the lease is kept, nobody can take the
run, and the holder's next append is stored. Until then no test told "busy" from "lost" on
a database: code that read one as the other, so that the holder's own appends could make
its lease lapse, passed every test (NP-4).
`lease_ttl` must be longer than `renew_every + lock_timeout`: a renewal still waits for a
lock on the whole leases table (one that only the owner or a superuser can take, such as
an `install()` that changes the table), and must still land in time after one. That bounds
one such wait. A stall kept up on purpose, by a lock request left waiting in the queue,
fails every renewal until it ends, whatever the settings (decision 5).

**Release** sets `holder` to NULL and keeps the epoch, so the next holder's epoch is
higher and an epoch is never used twice. It only touches the lease if it is still this
holder's. A release that fails is logged, not raised: the run's records are all stored,
and the lease frees itself when it runs out.

**The fence.** Every append begins with
`SELECT holder, epoch, ... FROM leases WHERE ... FOR SHARE`, in its own transaction:

- a journal that holds the run's lease writes only if the row still shows its holder name
  and its epoch. Otherwise `FencedError`: another worker took the run;
- a journal that holds no lease writes only if nobody holds a live lease on the run.
  Otherwise `FencedError` (hold `journal.lease()` while you write a run).

`FOR SHARE` keeps the lease row locked until the append commits, so no takeover can slip
in between the check and the insert: the takeover's update waits for the append. (`FOR KEY
SHARE` would not do: it lets an update of the columns outside the key through.)

**A run that was never leased** had no lease row in the first version, and `FOR SHARE`
locks only a row that exists. So a first `lease()` could be taken while an append without
a lease was in flight, and the record landed under a lease whose holder had not seen it
coming (P03). Now an append without a lease first makes the run's lease row (epoch 0), and
a first `lease()` waits until that append has committed, as a takeover does. The cost: one
more statement for an append without a lease (seven round trips instead of six), and one
small row per run. Option considered: a transaction-scoped advisory lock per run
(`pg_advisory_xact_lock`). But any role on the database may take any advisory lock, so
another program could hold a run's lock and stall it; a row that the policies cover can be
locked only by a session that acts for its tenant (decision 5).

**Fencing makes timing a matter of liveness, not safety.** If a worker is paused for any
length of time, however its renewals and timeouts are set, the worst that happens is that
it loses the run and its writes are refused. No setting can make two drivers both write.

**A lease that ran out is still its holder's until someone takes the run.** The same as
the SQLite journal: an expired holder that was only slow keeps working if nobody else
wanted the run.

**A worker frozen in the middle of a transaction** (a pause, a suspended laptop) would hold
the lease row locked, and with it the run. So each journal transaction also sets
`idle_in_transaction_session_timeout` to `lock_timeout`: the database ends a journal
transaction that sits waiting for its client that long, and its locks go with it. The
frozen append, once awake, fails without writing; its retry is fenced out
(`test_a_transaction_frozen_halfway_is_ended_and_gives_the_run_back`).

**Other options.** A session-level advisory lock per run (`pg_advisory_lock`) would free
the run the moment its holder's connection dies, with no TTL to wait out. It was not
chosen: the lock belongs to one session, so it is lost whenever the journal reconnects,
it does not work through a pooler in transaction mode, and it has no epoch, so it cannot
fence. A process id check, as the SQLite journal does on one machine, means nothing
across machines.

**Cost.** A worker that dies keeps its runs for up to `lease_ttl` (30 s by default). Lower
it if resumes must come sooner, keeping `renew_every + lock_timeout < lease_ttl`.

### 5. A tenant on every row, kept apart by row-level security and a key per tenant

**Choice.** `PostgresJournal(..., tenant="acme", tenant_key=key)`. Both tables carry a
`tenant` column, and row-level security is enabled and forced on both. Every policy
compares each row's tenant with `tenant()`, a function in the journal's schema:

- records: `read_own_runs` (SELECT) and `add_to_own_runs` (INSERT);
- leases: `own_leases` (every command).

`tenant()` returns the tenant that the setting `meshloop.tenant` names, but only if the
setting `meshloop.tenant_key` holds that tenant's key: its SHA-256 must equal the one stored
for the tenant in the `tenant_keys` table. Otherwise it raises `insufficient_privilege`, and
the statement fails; it never quietly finds no rows. Naming no tenant needs no key and gives
`''`, the runs of journals made without a tenant.

- `new_tenant_key(conninfo, tenant, schema)` makes a key (256 random bits, from `secrets`)
  and stores its SHA-256, never the key itself. It runs as the owner, like `install()`. A
  tenant's new key replaces its old one at once.
- `tenant_keys` belongs to the owner, and the application's role can neither read nor
  change it. `tenant()` is `SECURITY DEFINER`, so it reads the table as the owner, and so
  nothing it runs may come from anyone else. Its `search_path` is `pg_catalog`, then
  `pg_temp` (Postgres never looks in `pg_temp` for a function; left out, `pg_temp` would be
  searched first for tables, and a temporary table of the caller's could stand in for
  `tenant_keys`, which a test plants), and its body names every function and table with
  its schema: `pg_catalog.sha256(pg_catalog.convert_to(...))`, `<schema>.tenant_keys`.
  Until the re-check, the path was the journal's schema, then `pg_temp`, and `sha256` and
  `convert_to` were named bare. A role allowed to create objects in the schema made a
  `convert_to(text, text)`: Postgres preferred it to pg_catalog's `convert_to(text, name)`
  for the untyped `'UTF8'`, and ran it as the owner inside the key check, where it made the
  check pass for any tenant with no key, or wrote a key of its choosing over another
  tenant's (New 1). The tests plant both, with `CREATE` granted to the role.
- No role but the owner may create objects in the journal's schema, and the application's
  role reaches no more than `install(grant_to=...)` gives it. install() takes back what
  the tables' owner granted to the role and to `PUBLIC`, then grants what the journal
  needs. It refuses a schema in which every role may create objects (`CREATE` granted to
  `PUBLIC`, as on the `public` schema before Postgres 15), and an application's role that
  would still reach more, or less: below. A journal refuses to work as a role that reaches
  more. With `tenant()` pinned, objects made in the schema no longer reach the key check;
  these refusals are a second wall, for any statement that names something without its
  schema, and they keep the role from changing or emptying the tables, and from holding
  them up with a lock of its own (a lock it only asks for is another matter: below).
- **What counts as the role's reach.** Every role it may act as: itself, every role it
  belongs to and inherits from, and every role it belongs to without inheriting from it
  (`NOINHERIT`, or `GRANT ... WITH INHERIT FALSE`, Postgres 16), since it may still `SET
  ROLE` to it, or with `ADMIN` alone grant itself that (`pg_has_role(..., 'MEMBER')`
  counts all of these). It is refused, whatever it is granted, when any of them is a
  superuser, is not held to row-level security (`BYPASSRLS`), may read every row through
  replication (`REPLICATION`), owns the schema, a table or `tenant()`, before Postgres 16
  has `CREATEROLE`, which let a role grant itself any role but a superuser, or is one of
  the roles that may use the database server's own files and programs
  (`pg_read_server_files`, `pg_write_server_files`, `pg_execute_server_program`): through
  them a role reads, or writes, the tables' data files, past row-level security and every
  grant. Until the third check these three went through, and a role in
  `pg_execute_server_program`, with no tenant and no key, read another client's records
  straight out of the records table's data file (`COPY ... FROM PROGRAM`, V1-3). Owning the
  schema counts even with `CREATE` taken back: its owner may grant `CREATE` to itself again
  at any time, and drop any object in it. Then every privilege any of them, or `PUBLIC`,
  may use on the journal's objects, read with `has_*_privilege()`: `USAGE` and `CREATE` on
  the schema; `DELETE`, `TRUNCATE` and `TRIGGER` on each table (and `MAINTAIN`, which
  allows `LOCK TABLE`, from Postgres 17); `SELECT`, `INSERT`, `UPDATE` and `REFERENCES` on
  each column; and `EXECUTE` on `tenant()`. Anything beyond install()'s grants is refused,
  with where it comes from ("holds UPDATE on its tenant_keys table (granted to PUBLIC)",
  "(through role 'app_rw')"). install() also refuses a role that lacks what it grants:
  Postgres refuses a `GRANT` with only a WARNING, which psycopg does not raise, when the
  schema belongs to a role that did not let the tables' owner grant on it (NP-5).
- **Why, from the second check.** The first wall asked only `has_schema_privilege(role,
  'CREATE')`, which answers for the privileges held now, through inherited memberships.
  So it let through an application's role that owned the schema once `CREATE` was taken
  back, as install()'s own message advised: the role granted itself `CREATE` again, put a
  table of its own in place of `tenant_keys`, and read another client's runs; and a role
  that belonged, without inheriting, to a role that owned the schema or could create there
  (NP-1). And nothing read back the role's other rights (NP-2): `UPDATE` on `tenant_keys`
  for `PUBLIC` let the role set any client's key; `TRUNCATE` on the records for `PUBLIC`
  emptied every client's log (`TRUNCATE` is not held to row-level security); default
  privileges in a schema a DBA made (`ALTER DEFAULT PRIVILEGES ... TO PUBLIC`) gave every
  table `PUBLIC` `SELECT` and `UPDATE` as install() made it; and a read-write group the
  role belonged to let it read another client's runs and lock the leases table. The tests
  replay each of these, and more (`TRIGGER`, whose trigger would run inside every client's
  appends; `REFERENCES`, whose foreign key's check sees every row; `pg_write_all_data`; a
  grant to `PUBLIC` by a role other than the owner). Option considered: install() revokes
  every grant on its tables but its own, from every role. That would take rights from
  roles that are none of the journal's business (a reporting role, say); refusing only
  what reaches the application's role leaves them alone.
- Every journal transaction's settings statement also sets `search_path` to `pg_catalog,
  pg_temp`, for that transaction alone, and names each function it calls with its schema,
  since it is read before that setting applies and it carries the key. So no function or
  operator that a journal's statement names comes from a schema on the role's own path.
- The journal sets `meshloop.tenant` and `meshloop.tenant_key` with `set_config(...,
  true)`: for the current transaction alone, never for the session. It checks its key when
  it opens a connection, so a wrong key is `ConfigError` at the first use, never an empty
  log.
- The policies call `(SELECT tenant())`, which Postgres runs once per statement, not once
  per row: one primary-key lookup and one SHA-256.

**Why a key.** The first version compared each row with `meshloop.tenant` alone, and said
here that "the setting is not a password". The skeptic showed what that costs (P01): a
session of the application's role set `meshloop.tenant` to another client, read its runs,
and wrote an `approval_decided` into one of its runs that was waiting for a person; that
run's next resume paid, and nobody had approved. Now such a session needs the other
client's key, which only that client's workers hold. The test
`test_a_forged_approval_cannot_make_another_clients_run_pay` replays the attack.

**Other options.**

- Keep the setting and say so in the docs (the first version). It leaves this ADR's own
  Context false.
- One database role per client, with policies on `current_user`: the database's own
  logins tell the clients apart. But every client is then a role and a pool of its own (a
  pooler keeps connections per role), role names are shared by the whole cluster, and
  adding a client needs `CREATEROLE` while the system runs.
- `SECURITY DEFINER` functions for every operation, and no grants on the tables: the
  tables are out of the role's reach entirely. But the journal's SQL moves into plpgsql,
  and the functions still need a proof of the tenant, so this does not replace the key.

A key per tenant keeps one role and one pool for every client, adds one secret per client,
and costs one indexed lookup per statement.

**What the application's role can do.** `install(grant_to=role)` first takes back
everything the role held on the journal's schema and tables, and everything `PUBLIC` held
on the tables and `tenant()`, then gives the role `USAGE` on the schema (never `CREATE`),
`SELECT` and `INSERT` on the records, `SELECT` and `INSERT` on the leases and `UPDATE` of
their three lease columns (`epoch`, `holder`, `expires_at`), `SELECT` on the layout table,
and `EXECUTE` on `tenant()`. Nothing on `tenant_keys`; no `UPDATE`, `DELETE` or `TRUNCATE`
on the records; no DDL. Then it reads back what the role may use, as above. Since the
records have no UPDATE or DELETE policy, not even a role granted those could change a
record.

The `UPDATE` grant is on columns, not on the table, because `UPDATE` on a table lets the
role take any lock on it: one session holding `LOCK TABLE leases IN ACCESS EXCLUSIVE MODE`
stalled every client's appends and leases (P01). A column grant allows the journal's
statements, and no lock above `ROW EXCLUSIVE`, which those statements take anyway. A test
takes every lock the role may take on each of the four tables, one at a time, and a
client's journal keeps working through each. That closes the stall P01 found, by one
session that holds a lock. It does not close the same stall by two sessions: one that
holds a lock the role may take, and one that asks for a stronger lock, which the role may
not take, and waits behind it. Until the third check this paragraph left that out (V1-2):
below.

The tests type SQL by hand as that role. With acme's key, a query for another tenant's
rows returns none, an insert for another tenant is refused by the policy, and an update of
another tenant's lease changes nothing. Naming globex without globex's key (no key, a
guess, or acme's key), every statement on the tables fails, and a forged approval never
lands. `DELETE`, `TRUNCATE`, `DROP`, `ALTER`, a lock above `ROW EXCLUSIVE`, reading or
adding keys, and replacing `tenant()` are refused.

**What it does not protect against, said plainly.**

- **A key is the client.** Whoever holds acme's key acts as acme, with SQL of their own
  too, and such SQL can skip the journal's fence: the policies check the tenant, not the
  lease. Give a client's key only to the workers that serve that client.
- **One worker can end another's sessions.** A role may end, or cancel the statements of,
  the other sessions of its own role (`pg_terminate_backend`, `pg_cancel_backend`; checked
  on Postgres 16), so a compromised worker can cut the others' connections. A role in
  `pg_signal_backend`, which install() and a journal accept, may do the same to the
  sessions of every login role that is not a superuser: an install()'s, and the tables'
  owner's, among them (checked on Postgres 16 at the fourth check: without it, "permission
  denied"; with it, the other role's statement is cancelled, or its session ended).
  Either costs liveness, never a wrong write: an ended transaction rolls back, and retries
  are safe. (Until the fourth check, a cancel of the statement that carries a tenant's key
  also put the key into the error: the parameters, below.) Until the fourth check this
  named the role's own sessions alone, and not `pg_signal_backend` (V2-4).
- **Any session can stall a table by asking for a lock it may not have.** Postgres queues a
  request for a lock before it checks that the session may have it, and a request that
  waits holds up every later request that conflicts with it. So two sessions of the
  application's role, with no tenant and no key, can stall a journal table for as long as
  they like (V1-2): one keeps a lock its grants allow (`ROW EXCLUSIVE` on the leases, as an
  insert takes), and the other asks for a stronger one, with `CREATE RULE` (`ACCESS
  EXCLUSIVE`) or `CREATE TRIGGER` (`SHARE ROW EXCLUSIVE`), which waits behind it and is
  refused only when its turn comes ("must be owner"). Every client's statements on that
  table then wait behind the request, each for its `lock_timeout`, and fail: appends,
  renewals (so leases run out), takes (`StorageError`, decision 4), install(), and new
  connections, whose checks read the layout. Nothing is written wrongly, and the journal
  works again once the request ends: a test queues one on the leases, and one on
  `tenant_keys` (whose wait comes inside `tenant()`), and checks both. No layout of the
  journal's own closes this. Keeping the role out of the schema (no `USAGE`, every
  operation a `SECURITY DEFINER` function: the option set aside above) would keep it from
  asking for a lock on the tables, but not on Postgres's own catalogs, which every role may
  read: in a scratch database, a role with no grant of its own there asked for `pg_class` to
  itself (`CREATE RULE ... ON INSERT TO pg_catalog.pg_class`) behind its own open read of
  it, and while that request waited, a superuser's query of `pg_class` and a `CREATE TEMP
  TABLE` each gave up after their `lock_timeout`, and a new connection did not open within
  1.5 s; the request was then refused ("permission denied: "pg_class" is a system
  catalog"; Postgres 16). Like ending sessions, it costs liveness. Watch for sessions that
  wait for a lock (`pg_locks` where `NOT granted`), and end them.
- **What a role sets for its own sessions.** Any role may give its sessions defaults
  (`ALTER ROLE CURRENT_USER SET ...`), and every new session of the role starts with them,
  every client's workers included, until someone resets them (V1-4). A journal sets inside
  each transaction what it depends on, whatever the defaults: `READ WRITE` for a
  transaction that writes (`default_transaction_read_only = on` made every take and every
  append fail), `row_security = on` (with it off, every statement on the tables failed:
  closed, no row shown, but every client stopped), and `quote_all_identifiers = off` (with
  it on, the catalog prints names quoted, and a new connection's checks refused the
  journal's own tables; install() sets it too), as it already set `search_path`,
  `lock_timeout`, `idle_in_transaction_session_timeout` and `synchronous_commit`. It
  reads how long a lease has left as a number of seconds, never as an interval, whose
  printed form follows `IntervalStyle`: with `iso_8601`, psycopg could not read it, and a
  `lease()` of a busy run failed with `NotImplementedError`. A test sets each of these four
  as the role's default and checks that a client still leases, appends, loads and is told
  a run is busy. The settings that decide what the server writes out about a statement's
  parameters are pinned too, before anything is bound: the next item. Not pinned:
  `statement_timeout` and `idle_session_timeout` (and `transaction_timeout`, from Postgres
  17), which an administrator may set on purpose, and which make statements fail, never a
  wrong write. Until the fourth check, a `statement_timeout` of 1 ms next to a
  `log_parameter_max_length_on_error` of -1 also put a tenant's key into the error of a
  statement it ended (V2-1); with the pins, such an error quotes no parameter. Nor
  `local_preload_libraries`, libraries that every new session of the role loads before its
  first statement, so a default naming one that does not exist keeps every connection of
  the role from opening (FATAL; checked on Postgres 16). The fourth check read every other
  setting any role may set (142 on Postgres 16): planner costs and methods, memory,
  `exit_on_error` (which ends a session at its first error), `debug_parallel_query`,
  `client_connection_check_interval`, and the like change how a statement runs, or end a
  session, never what is written or what is shown; `transform_null_equals` and
  `standard_conforming_strings` change how SQL is read, and the journal's SQL compares
  nothing with `= NULL` (it only assigns one) and holds no backslash. These cost liveness,
  as ending sessions does; a role's defaults are listed by `\drds`, and reset with
  `ALTER ROLE ... RESET ALL`. A failing `local_preload_libraries` cannot pass for a pooler
  that refuses startup options either (the next item).
- **A key reaches the server as a statement parameter, and each record as one too.** The
  server decides what it writes out about a statement's parameters when it binds the
  statement to its values (Bind), from the settings in force at that moment, before any of
  the statement runs. Four of those settings any role may give its own sessions, every
  client's workers included: `log_parameter_max_length_on_error`, how much of each
  parameter an error, and any message raised while the statement runs, quotes in its
  CONTEXT (-1: all of it); and `debug_print_parse`, `debug_print_rewritten` and
  `debug_print_plan`, which log each statement's trees at LOG, a level the server log keeps
  under the default `log_min_messages` (a statement sent with parameters is planned at
  Bind, with their values in the plan as constants; its parse and rewritten trees are made
  before Bind, and hold `$1`, not the value, so those two are pinned only because it costs
  nothing, for any value ever written into a statement's text). So a journal pins all four
  (0, off, off, off) before it binds any statement, two ways, each enough alone (a test
  shows each alone):
  - at connect, as libpq startup options (`-c name=value`), after any that the connection
    string, or else `PGOPTIONS`, gives: startup options beat a role's defaults, and of two
    values for one setting the later wins. Not where a libpq service is named (`service=`
    in the string, or `PGSERVICE`) and the string gives no `options` of its own: libpq
    then takes the startup options from the service file, before `PGOPTIONS`, and any
    `options` the journal passed would replace them. So it passes none there, and libpq
    reads the file as it would without the journal. Until the fifth check it passed the
    pins there too, which silently dropped the service file's options, and used
    `PGOPTIONS` in their place (V3-1). Option considered: read the service file in the
    journal and merge. But libpq looks for it in a system folder fixed when libpq was
    built, which Python cannot see, so the journal could read another file than libpq
    does, or miss it. Option considered: refuse such a connection. That stops every
    deployment that keeps its connection details in a service file. Such a connection has
    the per-transaction pins alone, which hold alone (below);
  - and in every transaction, with `SET LOCAL`, in the same simple-query message as its
    `BEGIN`, which costs no round trip. A pooler in transaction mode may drop startup
    options (PgBouncer, with `ignore_startup_parameters = options`), and its connections to
    the server start with the role's defaults; this way reaches the server through any
    pooler.

  A pooler may also refuse startup options it does not know: PgBouncer, unless told to
  drop them, refuses the connection ("unsupported startup parameter"). Then the journal
  connects again without the pins, keeping the caller's own startup options, and logs a
  warning that says how to make the pooler drop them instead. Only a refusal of a
  connection that sent the pins is tried again, and only when the text from the message's
  last `FATAL:` or `ERROR:` to its end names a "startup parameter", is plain ASCII, and
  holds no quote mark (`"`, `'` or `` ` ``); any other failure is raised as it is, after
  one try. The quotes matter: a session of the application's role, with no tenant and no
  key, can make every new connection of its role fail with a `FATAL` that quotes a name it
  chose (`local_preload_libraries`, above), newlines and all, and until the fifth check a
  name that said "startup parameter" made a journal connect again without the startup
  options and log a warning that blamed a pooler (V3-2; the per-transaction pins still
  held). A name can hold a whole line of a pooler's refusal, under either severity, but
  the server's closing quote always follows it: `"` in English, and in some of the
  server's translations a mark outside ASCII (German `»…«`, French `« … »`), which is why
  only plain ASCII counts. Until the sixth check only a `FATAL` counted, and only `"` ruled
  a text out. So a pooler that sends its refusal as an `ERROR` (PgBouncer has, by many
  reports; not run here) got no second try, and every connection failed (V4-1); and under
  a translated `lc_messages` (a superuser's setting) a role's name would have passed for a
  pooler's refusal again (V4-3; only text shaped as those translations are was tested,
  since this server has no translations installed). Limits:
  - The rule rests on the server quoting the name, or following it with text that is not
    plain ASCII. A translation that did neither would let the name pass again. The cost
    is V3-2's: a second try without the startup pins, and a warning that blames a pooler;
    the per-transaction pins still hold.
  - Only the last address tried counts. psycopg tries each address a host resolves to
    (`localhost`: `::1`, then `127.0.0.1`) and joins their failures into one message, the
    last one last, and nothing in that text marks where one address's part ends that the
    role could not write too. So a pooler's refusal from an address tried before another
    gets no second try (V4-1). Give the pooler's address alone (`hostaddr=`, or one host
    that resolves to one address).

  A pooler whose refusal says something else, holds a quote mark, or comes from an earlier
  address gets no second try: the journal raises a `StorageError` that quotes it, and the
  pooler must be set to drop the options (`ignore_startup_parameters = options`).
  Option considered: a clear error instead. But the per-transaction pins hold alone, so
  the second try gives up only a second wall, and a journal works behind a pooler with no
  change to the pooler, within the limits above. (No pooler was run here: PgBouncer's
  behaviour is taken from its documentation, and the tests stand in for a pooler that
  refuses the options, and for one that drops them.) install() and new_tenant_key() send
  the pins at connect too, and try again the same way; their statements carry no key
  (new_tenant_key() sends the key's SHA-256, which is what the table keeps).

  Until the fourth check, the journal set `log_parameter_max_length_on_error` to 0 inside
  its settings statement, as its first `set_config`, and said here that only a cancel
  landing before that ran was logged the role's way. But that statement is the one that
  carries the key, and it is bound before any of it runs: with the role's default at -1,
  any error in it showed the key, in the server log, in the journal's own `StorageError`,
  and in its renewals' logged warnings. A session of the role, with no tenant and no key,
  cancelled its role's statements and found the key in 125 of 562 of a client's errors in
  15 s, and in 14 of 87 lines the journal logged (V2-1). And nothing pinned
  `debug_print_plan`: with it on as the role's default, the server logged a client's key
  in every transaction, and every record appended, with no error at all (V2-2).

  **What the administrator still controls.** The settings that log statements are a
  superuser's: `log_statement`, `log_min_duration_statement`, `log_min_duration_sample` and
  the sample rates, `log_duration`, and `log_parameter_max_length`, how much of each
  parameter those lines show (-1, all of it, by default). A server set to log the
  journal's statements logs their parameters, keys and records included: do not, or set
  `log_parameter_max_length` to 0. `log_min_error_statement` logs a failing statement's
  text, which holds `$1`, never a value. `log_lock_waits` and `log_error_verbosity` add
  messages and detail, and with the pins none of them quotes a parameter. `auto_explain`,
  where a superuser loads it, logs plans under settings of its own, each a superuser's
  (`auto_explain.log_parameter_max_length` among them); a role can load it for its own
  sessions only if an administrator put it in `$libdir/plugins`. And who may read the
  server's log, the administrator decides too.

  **Not pinned: `client_min_messages`.** It decides which of the server's messages also
  reach the client, here the journal's own connection, not which ones the server writes.
  psycopg drops a message that nothing listens for, and the journal listens for none, so
  what a role's `client_min_messages = log` sends its connections goes nowhere. With the
  pins, none of them holds a key or a record anyway, unless an administrator logs the
  journal's statements (above). The tests set it on the connections they listen to, to
  hear what the server logs.
- **A wrong key and an empty table.** A policy runs when a statement looks at a row, so SQL
  typed by hand with a wrong key may get an empty answer, rather than an error, from a
  table with no row for it to look at. It never sees a row this way. (The journal checks
  its key itself.)
- **One key per tenant.** A new key stops the old one at once: workers that still hold it
  fail (`StorageError` on the connection they have open, `ConfigError` when they open the
  next) until they get the new one. A rolling change would need two keys per tenant; not
  needed yet.
- **The tables' owner** is held to the policies (`FORCE ROW LEVEL SECURITY`), but it can
  switch FORCE off, and then sees every row. Keep the owner for migrations only.
- **A superuser**, and any role with `BYPASSRLS`, is never held to the policies: it sees
  every row, with no tenant and no key. A journal refuses to work as one, or as a role that
  belongs to one, and install() refuses to grant to one; neither can stop such a role from
  reading the tables outside the journal. Keep them away from the application.
- **Checked when a connection opens.** A journal checks the layout, the tables' columns,
  row-level security, what its role may reach, and its key when it opens a connection.
  Damage done after that (the owner switching row-level security off, a grant to `PUBLIC`)
  goes unnoticed until it reconnects. The policies, while they exist, still apply to every
  statement.
- **What a traceback tool keeps.** A tool that records each frame's arguments or locals
  with an error (pytest's report does; so can an error tracker, set to) records the
  connection string a journal or install() was given, the tenant key a journal was
  made with, and the record an append was given: whatever a frame holds. The journal's
  own messages and `repr` never show the first two (nor, since the fourth check, an error
  in which the server quoted the key or a record: above).
  Keep passwords out of connection strings (libpq reads `PGPASSWORD` and password files),
  and do not let such a tool keep the arguments of these frames. The tests hand
  the journal keys that a `repr` does not show, so a failing test's report shows neither
  (NP-6).
- **Not tried here.** The checks for `MAINTAIN` (Postgres 17) and for `CREATEROLE` (before
  Postgres 16) run only on those versions; the tests ran on Postgres 16 alone.

The tests pin down the owner (once FORCE is off), a superuser and a `BYPASSRLS` role that
is not a superuser, each seeing every row, and a replaced key failing on a connection that
is open.

### 6. `install()`: one versioned transaction, run by the owner

**Choice.** `await install(conninfo, schema, grant_to=app_role)` makes the schema (unless a
DBA made it already), the four tables (`layout`, `records`, `leases`, `tenant_keys`), the
primary keys (the only indexes the journal's statements need), the function `tenant()`,
row-level security and the policies, and records the layout version in the one-row
`layout` table. It is meant for deploy time, run as the role that will own the
tables. A journal never makes tables itself: on a schema without them, every operation is
`StorageError` ("run install() first"), and nothing is created.

- **Versioned.** `_MIGRATIONS` is a list of steps; step n turns layout n - 1 into layout n.
  `install()` runs the missing steps and records the new version. The layout version is
  about the tables; `Record.v` is about each record, and the two change independently.
- **One transaction.** DDL is transactional in Postgres, so a failed install leaves the
  schema as it was.
- **Idempotent and safe to race.** Installs of one schema take turns, so the later ones
  find the tables made, and two never change the same row of the catalog at once (two
  `GRANT`s on one table at once fail with "tuple concurrently updated"). Once the tables
  exist, they take turns on the layout table (`LOCK TABLE ... IN SHARE ROW EXCLUSIVE
  MODE`, which conflicts with itself), and no journal waits for that lock. Before, there
  is no table to lock, so the first installs take a transaction-scoped advisory lock keyed
  on the schema name. It sets `lock_timeout` to 5 s before either, since any role may take
  any advisory lock and hold it. Until the re-check it set the limit just after the lock,
  so that one wait had none: a session of the application's role took the lock, and
  install() waited as long as it held it (New 3). Now install() gives up after 5 s with
  `StorageError` (its cause `LockNotAvailable`), having changed nothing. The application's
  role, which may only read the layout table, can still hold up a turn on it, and would
  need no privilege on it at all (`USAGE` on the schema is enough): Postgres takes a
  statement's locks before it checks the statement's privileges, so a `PREPARE`
  of an `UPDATE`, a `DELETE` or an `INSERT` on the table, never run, keeps `ROW EXCLUSIVE`
  on it until its transaction ends (V1-1), and any session may queue a request behind
  such a lock (decision 5). So install() takes its turn only to change something (below).
- **Where nothing changed, it changes nothing.** Every worker may run install() as it
  starts. It first only looks: one pass over what it would make (the schema, the layout,
  the columns, the owners, row-level security, `tenant()`, the grants) that reads, and
  takes no lock but what each read takes (`ACCESS SHARE`, which waits only for a session
  that has, or has asked for, the table to itself). On a current schema that nobody changed
  since, that is all: it writes no row and takes no turn, so it waits for no lock that a
  journal or the application's role can hold, short of a request left waiting (decision
  5). Only when something differs does it take its turn, look again, and change what
  differs: it makes `tenant()` again, and grants and revokes, only where they differ from
  what it makes, and writes the layout row only after a migration. The first look is a
  savepoint, rolled back before the turn is taken, so that while an install waits for its
  turn it holds none of the locks its reads took. Kept, its read of the layout table would
  hold up an install whose turn it is and that migrates that table (`ALTER TABLE` needs
  the table to itself) while waiting for that very install: tried by hand, Postgres found
  the deadlock at once and failed the migration; let go, the migration went through, and
  a test checks that a waiting install holds no lock on the journal's tables. The third
  check found that install() of a current schema still took its turn every time, so a
  session of the application's role that held a `PREPARE`d `UPDATE` of the layout table
  (above) made each one fail after 5 s (V1-1): the second check's fix of NP-8 had not
  held. That check had found that a session of that role holding the advisory lock made
  every install() fail after 5 s (NP-8), and that only taking turns on the layout table
  instead would not have been enough: a `GRANT` or `REVOKE` rewrites the object's row in
  the catalog, and so waits for any transaction holding that row, and any role with a
  privilege on the object can hold it with a `GRANT` of its own left open, even one that
  grants nothing (only a WARNING). Each of `GRANT USAGE ON SCHEMA`, `GRANT SELECT ON
  layout` and `GRANT EXECUTE ON FUNCTION tenant()`, left open by the application's role,
  held install() up for its 5 s (checked on Postgres 16). A test holds all of them, the
  advisory lock, table locks, and `PREPARE`d `UPDATE`, `DELETE` and `INSERT` statements on
  the layout table and on `tenant_keys` at once, and install() of a current schema returns
  at once; another checks that it writes no row (each row's `xmin` stays). What is left:
  any role can still make the first install of a schema fail, after 5 s each time, by
  holding the advisory lock, and a repair or a migration the same way, by holding a lock
  on the layout table (a `PREPARE`, above); and a repair or a migration, which changes a
  table, still waits up to 5 s for the journals' transactions on it. While a repair waits
  for its turn, no journal waits for it: a test holds the turn up, and a new journal
  appends and loads meanwhile.
- **Careful.** It refuses (`LogError`, nothing changed) a database whose encoding is not
  UTF8, a schema holding a journal table that meshloop did not make, a damaged layout, a
  layout from a newer meshloop, a policy on the journal's tables that it did not make,
  tables and a `tenant()` that do not all have one owner, a schema in which other roles
  may create objects, and an application's role that reaches more than it gives, or less
  (decision 5). "Did not make" is checked column by column: each table must have exactly
  the columns install() makes, with their types, NOT NULL and collations. (The first
  version trusted the layout row: hand-made look-alike tables with a layout row were taken
  as installed, and journals ran on them with no row-level security, P13.) A collation
  decides which texts are equal, and until the third check it was not compared: the owner
  gave the records' tenant a case-insensitive collation (dropping the two policies on it
  to do so), install() made the policies again and returned, and client 'ACME', with a key
  of its own, read acme's runs (V1-5). A test replays it. A missing primary key is not
  looked for: every write would then fail, since the journal's `ON CONFLICT` needs it.
- **One owner.** A superuser may give one table, or `tenant()`, to another role, which may
  then switch row-level security off there, set any key, or change what `tenant()` checks:
  given the records, the application's role reads every client's runs. A journal refuses
  such a schema, and install() refuses it before it changes anything (before the second
  check it failed with `StorageError` "permission denied", or "must be owner"). No test
  covered this check until then (NP-3); three now do: the records and `tenant()` given to
  the application's role, and `tenant_keys` given to another role.
- **It puts back what was taken away or changed.** It makes `tenant()` again where it is not
  exactly as it makes it, switches row-level security on and forces it wherever someone
  undid that, makes again each of its policies that is missing or not exactly as it makes
  them, and makes the grants exactly its own again. It changes only what differs, because
  `ALTER TABLE ... ROW LEVEL SECURITY`, `CREATE POLICY` and `DROP POLICY` take the table's
  strongest lock: they wait for every open transaction on the table, and every statement
  after them waits too. Every worker may run install() as it starts, and no worker's start
  should hold up the others' appends. `CREATE OR REPLACE FUNCTION`, `GRANT` and `REVOKE`
  wait for no transaction on the tables (each was checked on Postgres 16), only for one
  that holds the object's row in the catalog (above). install() waits at most 5 s for any
  lock, then fails and changes nothing. A policy it did not make it refuses rather than
  drops: it is not meshloop's.
- A journal refuses (`LogError`) a schema whose layout differs from its own, whose tables
  are not the ones install() makes, whose row-level security is not exactly what install()
  makes, or where its own role reaches more than install() gives it (decision 5): its
  tenant might keep no client apart there. "Exactly": row-level security on and forced on
  both tables; each policy's command, `PERMISSIVE`, roles, and `USING` and `WITH CHECK`
  expressions as install() makes them, and no other policy on the journal's tables; and
  `tenant()`'s body, language, `SECURITY DEFINER`, volatility, `search_path` and return
  type as install() makes them, with the tables' owner as its owner. Until the re-check
  only the policies' names were compared: an extra policy `USING (true)`, `read_own_runs`
  changed to `USING (true)`, and a `tenant()` that checks no key each went unnoticed, and
  install() kept the first two (New 2).
- **The cost of comparing in full.** Expressions are compared as Postgres prints them back
  (`pg_get_expr`), and that was checked on Postgres 16. A Postgres that prints them some
  other way fails closed: install() makes the policies, reads them back and refuses
  ("please report it"), and a journal refuses the schema. So run these tests against a new
  major version of Postgres before using it.

Layout 1 was never released, so the follow-up fixes changed its one step in place: it now
also makes `tenant_keys`, and row-level security moved out of it, into what install()
redoes every time. A schema installed by the first version has three tables, and is
refused as damaged: drop it and install again. A schema installed before the re-check has
the earlier `tenant()`: a journal refuses it until `install()` runs again, which makes
`tenant()` anew.

### 7. Names are quoted identifiers, never pieces of SQL

Every statement gets its schema and tables from `psycopg.sql.Identifier`, and every value
(tenant, run id, record) is a parameter sent apart from the statement. The tests install
and use the journal in schemas named `x"; DROP SCHEMA public CASCADE; --`, `select`,
`नमस्ते 🙂`, and others: each is only ever a name.

Building this found one gap in psycopg: it does not escape `%` inside a quoted identifier,
and reads it as the start of a parameter when the statement has parameters. A schema
called `50%` makes every statement fail. So schema and role names may not hold `%` (nor a
NUL), and must fit in 63 bytes, the length past which Postgres cuts names short (two long
names could otherwise end up naming one schema). Names starting with `pg_` and
`information_schema` are refused. Run ids and tenants may hold any text up to 1024 bytes
except NUL, which a Postgres text cannot hold.

### 8. Two connections per journal, no pool

**Choice.** A journal opens one `psycopg.AsyncConnection` for its work on first use and
keeps it: its loads, appends, takes and releases take turns on it (an `asyncio.Lock`). The
renewals of the leases it holds run on a second connection, with a lock of its own, opened
when the first renewal is due and closed when the journal releases its last lease. Each
reconnects after a failure. No connection pool, and no dependency beyond psycopg.

**Why a second connection.** On one connection, a renewal waited behind every operation
queued before it, and each of those may wait up to `lock_timeout` for a lock. In the
skeptic's P04, four appends to other runs, stuck behind locks, held a renewal back past
the lease's end, and another worker took the run from a holder that was alive and well. On
a connection of its own, a renewal waits only for its own statement. Option considered:
renewals first in the queue of the one connection. A renewal would still wait for the
operation in flight, so the bound would grow by up to one more `lock_timeout`, and the
queue would be more code to explain. Cost: a second connection while the journal holds a
lease. (Until the re-check it stayed open until the journal was closed, New 5.)

**Why a renewal skips a locked row.** The renewals of all of a journal's leases take turns
on that one connection, so a renewal that waited for its row held up the others. In part 3
of the re-check's P04, a journal held five leases, and another transaction held four of
their rows locked (`FOR SHARE`, as an append without a lease does, or `FOR UPDATE`). The
fifth lease, whose row nobody had locked, ran out at about 1.05 s, and another worker took
it from a holder that was neither paused nor slow; the holder's next append was
`FencedError` (the rest of F3). Now a renewal never waits for a row (decision 4), so one
lease's renewal does not depend on locks on the others, and `renew_every + lock_timeout <
lease_ttl` is again the whole bound: only a lock on the whole leases table holds a renewal
up, for `lock_timeout` at most. Only the owner or a superuser can take one, but any session
that may name the table can ask for one and leave the request waiting its turn (decision
5); until the third check this said the application's role could not hold a renewal up
(V1-2). Option considered: a connection per lease. Each renewal would be independent too,
at the cost of one connection per lease held; skipping a locked row costs none.

**Why no pool.** An append takes about 1.5 to 2 ms (below), so one connection carries about
500 appends a second, and a Distribution OS worker writes a few events a second per post. A
pool (`psycopg_pool`) would add a dependency, background tasks and a lifecycle to manage,
for throughput nobody needs yet. Need more? Make more journals (each is one connection),
or put PgBouncer in front: every setting the journal needs is set inside each transaction
and it prepares no statements, so it works through a pooler in transaction mode. Its
startup options are a second wall only, which a pooler may drop or refuse (decision 5).

**Event loops and fork.** A journal works on one event loop at a time. When the loop
changes (each `asyncio.run` makes a new one), it opens a new connection there; while
another loop is running it, using it is a `RuntimeError`. After `fork()`, the child drops
its copies of the connections without closing them (closing would end the parent's session,
since they share the socket) and forgets the parent's leases; the test checks that the
parent's session still answers after the child is gone. This is the effect JOURNAL-3 asks
of the JSON lines journal; a pid check at each use needs no global registry of journals.

**Cost.** A journal shared by many concurrent runs serialises their writes. One journal per
worker, or per client, is the intended use.

### 9. Errors

- `StorageError` for every failure of the database or the connection, with the psycopg
  error as `__cause__` (JOURNAL-12): retrying is safe.
- `RunBusyError` for a run whose lease is live, and for one whose lease row stayed locked
  for `lock_timeout` (decision 4). A take that waited as long for a lock on a whole table
  is `StorageError`: the database, not the run, is busy (until the third check it was
  `RunBusyError` too).
- `LogError` for a log that breaks the rules: the write rule, a damaged or foreign layout,
  tables install() did not make, row-level security that is not what install() makes,
  tables and a `tenant()` that do not all have one owner, a schema in which every role may
  create objects, an application's role that reaches more than install() gives it (or,
  for install(), less: decision 5), a record that would not read back as itself, a stored
  record that cannot be read exactly (it is never skipped: CHAOS-13).
- `FencedError(LogError)` when the caller may not write the run. It is the class in
  `meshloop.errors` that the SQLite journal raises too (moved there at the merge, slot M1);
  `meshloop.journal_postgres.FencedError` is the same class.
- `ConfigError` for settings that cannot work, raised when the journal is made: among them
  a tenant without its key, and a key without a tenant. A key that is not the tenant's is
  `ConfigError` at the first use. A connection string libpq cannot read is refused without
  repeating it, since libpq's own message may quote the password; no message repeats a
  key; the journal's `repr` shows only the schema and tenant.

### 10. Tests reach only the throwaway database

The suite's network guard (`tests/nonet.py`) could not see libpq at all: libpq opens its
sockets in C, past Python's `socket` module. It now checks psycopg's own first step, the
function of `psycopg.generators` that a psycopg connection calls before libpq opens a
socket. The one exception: a test marked `integration("postgres")` (the repo's existing
marker for tests that need running services, with the service as its argument) may
connect to a loopback TCP address at the port of `MESHLOOP_PG_DSN`, and only while that
variable is set and names this machine. Everything else is `NetworkBlocked`, and so is any
connection that names a libpq service (`service=` in the string, or `PGSERVICE` or
`PGSERVICEFILE` set): a service file's host and port beat the ones the guard reads, so
through one, a marked test reached a port the guard never saw (P12). Without the variable
the Postgres tests skip, so the default suite stays offline. Each test gets its own schema
and its own two roles (owner and application), all dropped when it ends.

**The step the guard hooks is found, not assumed.** Which function a connection calls first
moved within psycopg 3.3: 3.3.4 and 3.3.6 call `connect()`, and 3.3.11 calls
`connect_start()` (and keeps a `connect()` that no connection calls). When the guard is
imported, it opens a connection with `psycopg.connect` and one with
`psycopg.AsyncConnection.connect`, to a unix socket in a folder that does not exist, with
a stand-in in each candidate's place, and it hooks the first candidate that both reach.
When there is none, the whole run fails at import. Until the re-check it hooked
`connect_start()` by name, while the extra allowed psycopg 3.2: with 3.3.4 or 3.3.6
installed, importing the guard failed with an `AttributeError`, and a psycopg that kept
`connect_start()` but stopped calling it would have gone past the guard unseen. The extra
now needs psycopg 3.3 (`>=3.3,<4`): the journal and its tests were run with 3.3.4, 3.3.6
and 3.3.11, never with 3.2.

No connection string that a test makes holds a password. pytest prints every argument of
every frame in a failing test's traceback, and psycopg rebuilds the connection string inside
`connect()`, so a password in one reached the report (New 4). libpq gets the DSN's password
from `PGPASSWORD`, set while a test's schema and roles exist, and the application role's
from a password file of that test's own (`passfile=`, with `password=''`, which keeps
`PGPASSWORD` from applying to the role). The DSN's password is never written to a file. A
test makes install(), new_tenant_key() and a journal each fail, and checks pytest's full
report of each for every password and key.

The conformance suite runs again on Postgres
(`tests/conformance/test_conformance_postgres.py`) with every row of its table, each with
a deadline of at least the suite's own 5 s. One row gives itself 1 s, for a log in memory
or in a file, since the bug it looks for is a hang. On Postgres every step of a story
opens a new journal on a connection of its own, and on a loaded machine that second ran
out in about half the runs, on the code before the sixth check and after it alike (V4-2):
with 30 ms added to each round trip, the row fails at 1 s and passes at 5 s, as the
suite's other rows do. A hang still runs past 5 s.

## What it does not do

- No pool, no LISTEN/NOTIFY, no streaming of new records to readers. A reader polls with
  `meshloop.journal.read_after`, which uses `load_after` here: only the newer records are read.
- No retention: runs are never deleted. A cleanup job would need its own role with
  `DELETE`, outside the journal.
- No checksums of its own. JOURNAL-6's checksums are a detail of the JSON lines format;
  here the database guards its pages (enable data checksums at `initdb` for that).
- No instant takeover of a dead worker's runs: they wait out `lease_ttl`. `unfinished()`
  (for `meshloop.recovery`) lists them before that, and a scan leaves them alone until the
  lease has run out. It lists one tenant's runs, since a journal sees one tenant, and steps
  through the primary key's index from run to run: no new index, no change of the layout.
- No look for triggers or rules on the journal's tables. A rule needs the table's owner,
  and a trigger the owner or `TRIGGER` on the table; a superuser may add either. A journal,
  and install(), refuse an application's role that holds `TRIGGER`, owns a table, or is
  or belongs to a superuser (decision 5), so only the owner or a superuser can add one, and
  both are trusted.
- No fence in the database itself: the policies check the tenant, not the lease, so SQL
  typed by hand with a client's key can skip the journal's lease checks (decision 5).
- One key per tenant: no rolling change of keys (decision 5).
- No automatic install, and no downgrade of a layout. A change of the layout is a forward
  migration in install(), tested from the layout before it (default taken 2026-12-26, owner
  to confirm); layout 1 is still the only one.
- No cache of a run's records between appends (JOURNAL-13 asks the JSON lines journal to
  keep its parse): each append reads only `max(seq)` and, for a retry, the one record at
  its seq. A cache would need invalidation across workers.
- `connect_timeout` and TCP keepalives are left to the connection string. Set them in
  production: a half-open connection costs liveness (the lease may run out), never safety.

## Measurements

Postgres 16 in Docker on the same laptop (Apple silicon, with other heavy jobs running),
psycopg 3.3 binary, Python 3.14, connected as the application's role, so row-level
security (and, since the follow-up fixes, the key check) applies to every statement. Two
runs each; the first version was measured again the same way, side by side:

| What | First version | Now |
|---|---|---|
| append without a lease, median | 1.47 to 1.60 ms | 1.94 to 1.97 ms |
| append under a lease, median | 1.59 to 1.60 ms | 1.53 to 1.70 ms |
| lease taken and released, median | 2.19 to 2.75 ms | 2.75 to 2.80 ms |
| load of 300 records, median | 2.4 to 2.8 ms | 2.4 to 2.6 ms |
| 1,000 appends from 10 tasks through 2 journals | 1.13 to 1.30 s | 1.38 to 1.39 s (about 720 a second) |

An append under a lease is six round trips (BEGIN, settings, fence, next seq, insert,
COMMIT). One without a lease is seven, since it makes the run's lease row first (decision
4): that is the difference in the first and last rows. A take is five (BEGIN, settings,
lease row, update, COMMIT); a renewal (one statement, which skips a locked row), a release
and a load are four each. Opening a connection checks the schema in one read-only
transaction: BEGIN, settings, the layout, the columns, the tables, `tenant()`, the
policies, the roles the journal's role may act as, what they may use (these two replaced,
at the second check, one statement asking whether the role may create objects in the
schema), the key (with a tenant), and COMMIT. Pipeline mode could cut round trips; it was
not needed. No check's fixes add a round trip to an append, a take, a renewal or a load
(the third check's add three settings to the settings statement, and `READ WRITE` to the
BEGIN of a transaction that writes; the fourth check's add four `SET LOCAL`s to the BEGIN's
message, and take one `set_config` out of the settings statement), and they were not
measured again. install() of a
current schema writes nothing, and since the third check it takes no turn either: one
transaction that only reads.

## Spec rows followed

From the fix round's spec (section 3.1, with the addendum):

- **JOURNAL-11**, both sides: `append` refuses `Record(v != 1)` and any record whose text
  would not read back as the same record (an integer of 5,000 digits, which its own reader
  refuses; a NaN time, which reads back as none); `load` parses with
  `events.load_record`.
- **JOURNAL-12 / CHAOS-14**: `StorageError` with the psycopg error as `__cause__` from
  `load`, `append` and `lease`. One exception: a take whose lease row stays locked for
  `lock_timeout` is `RunBusyError` (the psycopg error still its `__cause__`), since the run
  is busy, not the database broken (decision 4). A take that waits as long for a lock on a
  whole table is `StorageError`, as the rule says.
- **JOURNAL-M1**, the journal's half: `load` creates nothing (a read-only transaction; no
  row, no lease).
- **CHAOS-13**: a stored record that cannot be read is `LogError`, never left out. (There
  is no torn last line here: a transaction is all or nothing.)
- **JOURNAL-6**: no checksum field in `Record`.
- **JOURNAL-3 / CHAOS-4**: fork safety, by a pid check (decision 8), for both
  connections. CHAOS-4's "a resume succeeds at once" after the driver is killed is the one
  place this journal differs: the run waits out the lease (decision 4).
- **JOURNAL-4**: however `lease()` ends (an error, a cancel, a cancel while taking the
  lease), the run is released or frees itself, and this journal's own bookkeeping is
  cleared in a `finally` that cannot be skipped.
- **JOURNAL-9**: two writers without a lease cannot both store one seq (the primary key).
- **Spec section 6** (what the SQLite journal must know, which applies here too): strict
  parsing, `StorageError` for storage failures and plain `LogError` for a bad log, no
  checksums in `Record`, every event type round-trips (the shared tests' `RECORDS` hold
  one of each).
- **Addendum W1-SQLITE-a**: an `Agent` never closes the journal it is given; the docstring
  says to close a journal you made.

## Consequences

- One new module, `meshloop.journal_postgres`, and an optional extra in `pyproject.toml`.
  `import meshloop` never imports psycopg.
- mypy passes with psycopg installed and without it: the psycopg imports carry
  `# type: ignore[import-not-found, unused-ignore]`, so CI's lint job, which installs the
  core dependencies only, works as it is (the first version gave 5 errors there).
  Installing the extra in the lint job (`pip install ".[postgres]" --group dev`) would let
  mypy check the module against psycopg's own types, which is stricter: recommended. The
  test jobs need nothing: without psycopg the Postgres tests skip. A job with a Postgres
  service and `MESHLOOP_PG_DSN` set would run them.
- Deploying: run `install()` as the owner, then `new_tenant_key()` once per client, and
  give each client's workers its key with their other secrets.
- `tests/throwaway_postgres.py` (the per-test schema and roles) should join the paths CI
  lints.
- A CI job with Postgres should run these tests against more than one major version of
  Postgres, since a journal compares its policies as Postgres prints them (decision 6), and
  with the oldest psycopg that the extra allows. Postgres 15 and 17 would also run the
  checks for `CREATEROLE` and `MAINTAIN` that Postgres 16 skips (decision 5).
- Schemas installed before the re-check need `install()` once more (decision 6). So does
  one where the tables' owner granted `PUBLIC`, or the application's role, more than
  install() does: a journal refuses it until install() takes that back. A journal must
  connect as a role that reaches no more than install() gives it, so never as the owner, a
  superuser, a `BYPASSRLS` or `REPLICATION` role, a role that may use the server's files or
  programs (`pg_read_server_files`, `pg_write_server_files`, `pg_execute_server_program`),
  a member of any of them, or a member of a group holding more on the journal's tables
  (decision 5).
- Operations should watch for sessions that wait long for a lock, and for defaults set on
  the application's role: either can stall every client, though neither can make a wrong
  write (decision 5).
- Behind PgBouncer, a journal (and install()) logs a warning at each new connection unless
  the pooler drops startup options it does not know (`ignore_startup_parameters =
  options`); either way, every transaction pins what the server writes out about
  parameters. Never let the server log the journal's statements with their parameters
  (`log_statement`, `log_min_duration_statement`, with `log_parameter_max_length` above 0 or
  -1): they hold the tenants' keys and the records (decision 5).
- A connection string that names a libpq service, and gives no `options` of its own, gets
  the service file's startup options, as libpq reads them, and not the journal's pins at
  connect; every transaction still pins them (decision 5).
- Behind a pooler that refuses startup options, give the pooler's address alone: a
  refusal from an address psycopg tried before another one gets no second try, and the
  journal raises a `StorageError` (decision 5).

## Decision (owner)

The decisions above, as written: default taken 2026-12-25, owner to confirm.
