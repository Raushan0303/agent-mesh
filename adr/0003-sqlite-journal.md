# 0003: A SQLite journal with fenced leases

- Status: proposed
- Date: 2026-12-24

## Context

A run is an append-only log, and `arun` holds the run's lease while it drives it, so two
callers never drive one run at once ([One driver per run](../DESIGN.md#one-driver-per-run)).
`JsonlJournal` gives that on one machine: one file per run, and a lease that is an OS lock
(`flock`). The lock dies with its process, even after `kill -9`, and it never expires.

"Never expires" is the problem for production. Many worker processes share a machine, and
a worker can stop without dying: `SIGSTOP`, a debugger, a long GC pause, a suspended VM, a
thread stuck in a tool. Its runs stay locked until a person kills it. The fix is a lease
that expires, so another worker can take the run over. But an expiring lease alone is
unsafe, because the old holder does not know it lost the run. This is the case to guard
against, step by step:

1. Worker A drives run `r`. The model asks for `send_email`. A is paused in the
   `before_tool` hook, before it writes `tool_started`.
2. A's lease expires. Worker B takes `r`, replays the log, gets the same model reply,
   writes `tool_started` at seq 2, sends the email, and finishes the run.
3. A wakes up and appends its `tool_started` at seq 2. `decide()` is pure, so A's event
   equals B's field for field: same call id, same idempotency key.

The journal's seq rule takes an identical event at a taken seq for a harmless retry, so
the append "succeeds" and A sends the email a second time. The test
`test_without_the_fence_the_paused_worker_sends_the_email_twice` runs exactly this story
with the fence switched off, and the email goes out twice.

DESIGN.md already names the answer for Layer 3: each lease gets an **epoch**, and the
journal refuses appends from an older epoch. The epoch is a fencing token, as in Martin
Kleppmann's "How to do distributed locking" (2016). The token only works if the storage
checks it on every write, in the same atomic step as the write.

## Options

**A. Expiring leases in a SQLite table, fenced by an epoch checked inside every append's
transaction.** One file holds every run. Taking a lease writes the run's next epoch;
every append checks, in its own write transaction, that this journal still holds the run
at that epoch.

**B. OS locks, as in `JsonlJournal`, with the records in SQLite.** Safe on one machine
without fencing, because a lock never expires. But a stopped worker keeps its runs
forever, each run needs a lock file beside the database, and the design does not carry
over to a database on another machine, where no OS lock exists.

**C. A SQLite write transaction held for the whole run, as the lock.** SQLite has one
writer per file, so one long run would block every other run. Rejected.

**D. Expiring leases, checked only when a lease is taken.** The story above sends the
email twice. Rejected.

**E. Expiring leases, with the seq rule as the fence.** A different record at a taken seq
is already refused, so a stale writer usually fails. But not always: the identical
`tool_started` passes. Rejected, and kept as the mutation test that proves the fence in A
matters.

## Recommendation: A

### The lease

```
leases(run_id TEXT PRIMARY KEY, holder TEXT, epoch INTEGER NOT NULL, expires_at REAL NOT NULL)
```

- **Take**, in one `BEGIN IMMEDIATE` transaction: read the row. If a live holder has it,
  raise `RunBusyError` at once, naming the holder and how long its lease has left.
  Otherwise write `epoch + 1` (1 for a new run) and `expires_at = now + lease_ttl`.
- **Renew**: `UPDATE ... WHERE run_id = ? AND holder = ? AND epoch = ?`. A renewal never
  takes a run back. If no row matched, the run was taken over, and a warning is logged.
  The lease runs out `lease_ttl` after the last renewal that worked, so each renewal is
  due `renew_every` (default `lease_ttl / 3`) after the start of that one, and a renewal
  that fails is tried again after a tenth of `renew_every`, not a whole one. With the
  defaults (30 s, 10 s, `busy_timeout` 5 s), a renewal that waits 5 s for another writer
  and fails at 15 s is tried again at 16 s and lands by 21 s, well before 30 s.
- **Release** when the block ends: the holder becomes NULL and the epoch stays. Rows are
  never deleted, so an epoch is never handed out twice.
- **Append**, in one `BEGIN IMMEDIATE` transaction: check the lease first, then the seq
  rule, then insert. A journal that holds the run must find its own holder and epoch in
  the row, or it gets `FencedError`, even for an identical record. A journal with no lease
  on the run may write it only while nobody else holds a live lease, so the plain
  `Journal` protocol still works without leases.
- `FencedError` is a subclass of `LogError`. Callers that catch `LogError` keep working,
  and a caller that wants to tell "you lost the run" apart can.

`BEGIN IMMEDIATE` takes the write lock before the first read, so nobody can take the run
between the check and the insert, and the wait for the lock uses the busy timeout. A
deferred transaction that reads first and writes later fails at once with
`SQLITE_BUSY_SNAPSHOT` if another process committed in between, and waiting cannot fix
that.

A holder is named `<pid>@<host>/<space>/<random>`. The pid and host tell a person who
holds a run. They also give a shortcut that an OS lock has and a timed lease lacks: a
lease whose holder ran on this host, and whose pid no longer exists, can be taken at
once, so a crashed worker frees its runs immediately, not after `lease_ttl`. A reused pid
looks alive, which only delays a takeover until the lease expires. Unsure always means
"alive".

"Its pid no longer exists" is only proof when both processes see the same pids. Two
containers can share a host name (Docker's `network_mode: host`, Kubernetes'
`hostNetwork`) and a volume, each in a PID namespace of its own: a pid missing in one may
be alive in the other, and both are often pid 1. So `space` names the pids a holder is one
of. On Linux it is a digest of the boot id (`/proc/sys/kernel/random/boot_id`) and the PID
namespace (the device and inode of `/proc/self/ns/pid`). macOS has one PID space per
machine. Elsewhere, and whenever `/proc` cannot be read, it is unknown (`-`). The shortcut
is taken only when the holder's space is known and is this process's own; a holder in
another namespace is named as one in messages ("process 1 in another PID namespace on
host"). The fence never depended on any of this: a wrong guess would only have broken
"refused at once", by letting a live run be taken over.

### Clocks

Lease times are seconds on `time.time`, which every process on one machine shares. The
clock decides only **when** a run may be taken over. Whether a write lands is decided by
the epoch, inside the transaction. So a clock that jumps forward can cost a holder its run
early (its next append is fenced, which is safe), and a clock that jumps back delays a
takeover by the size of the jump. No clock error can put two writers into one log.

`time.monotonic` was considered and rejected. The processes of one boot share it, but it
starts again at a reboot, and the leases table survives one: a lease written before the
reboot would look valid for as long as the machine had been up.

`lease_ttl` must be longer than `renew_every + busy_timeout`, checked when the journal is
made (`ConfigError`), so a renewal that waits for another writer still lands in time. That
is the minimum. Whether a lease also outlives a renewal that fails depends on the
settings; the defaults leave room for two failed renewals that each waited
`busy_timeout`.

### Durability: `synchronous=FULL`, not `NORMAL`

SQLite's documentation, on WAL mode: "A transaction committed in WAL mode with
synchronous=NORMAL might roll back following a power loss or system crash." With `FULL`,
"an additional sync operation of the WAL file happens after each transaction commit". The
agent acts on a record as soon as `append` returns: it sends the email that a
`tool_started` announced. If a power cut then took the `tool_started` back, the resumed
run would not know the email went out, and could send it again. So every append is
synced before it returns, as `JsonlJournal` promises. The cost is one fsync per append,
measured below. `full_fsync=True` adds `F_FULLFSYNC` on macOS (SQLite's
`PRAGMA fullfsync` and `checkpoint_fullfsync`), off by default as in SQLite and
`JsonlJournal`.

A retry that finds its record already stored writes the stored copy again
(`INSERT OR REPLACE ... SELECT`), so the retry's own commit is synced and covers it. The
reason: a writer killed after writing a commit but before syncing it leaves frames that
the next opener's recovery can read back from the OS cache, though no fsync covered them.
A plain no-op would return "stored" for a record a power cut could still take away.
(`UPDATE ... SET x = x` does not work for this: SQLite writes no WAL frame for a page that
did not change, so there is nothing to sync.)

### Threads

All database work runs on the journal's own threads, never on asyncio's default executor,
where hung sync tools could hold up a commit. One writer thread owns the only connection
that writes (SQLite admits one writer per file anyway). Each `load` opens a read-only
connection (`mode=ro`) on one of four reader threads, so a load never waits for a write
and never writes a record or a lease. A cancelled `append` waits for its thread to finish
before `CancelledError` is raised, so the caller knows the write has committed or rolled
back.

A read-only reader still needs the WAL's two companion files: `-wal`, and `-shm`, the
shared memory where every reader records what it reads. While a writer has the file open
they exist. When none has (the last writer to close folded the WAL into the file and
removed both), SQLite creates them for the read, mode 0600 like the file, and leaves them
for the next writer, whose last close removes them again. The file itself does not change.
A reader that may not create files in the folder therefore reads only while a writer is
connected, and otherwise gets a `LogError` that says so. The alternative, SQLite's
`immutable=1`, reads without locks, and a writer that connects during the read could
change pages under it; it was rejected.

A journal is closed with `close()` (returns at once; the connection is closed on the
writer thread before the interpreter exits at the latest), `await aclose()` (waits until
it is closed), or `async with SqliteJournal(path) as journal`. A journal never closed keeps
its connection until exit, and Python 3.13 and later then warn
(`ResourceWarning: unclosed database`). An `Agent` never closes the journal it is given,
since other agents may share it.

### The file

```
schema_version(id INTEGER PRIMARY KEY CHECK (id = 1), version INTEGER NOT NULL)
records(run_id TEXT, seq INTEGER CHECK (seq >= 0), v INTEGER, at REAL, event_json TEXT,
        PRIMARY KEY (run_id, seq))
leases(...)  WITHOUT ROWID
```

(Abridged: `_MIGRATIONS` in the module has the exact statements, with `NOT NULL` on every
column but `at` and `holder`.)

- The table layout has its own version, separate from `Record.v`. `_MIGRATIONS[n - 1]`
  turns layout `n - 1` into `n`. A writer runs the missing steps and records the new
  version in one transaction, and SQLite's DDL is transactional, so a crash during a
  migration leaves the old layout whole.
- `load` never migrates, because it only reads. A newer meshloop keeps one load query per
  older layout it may still meet.
- Every write transaction checks the layout first. During a rolling deploy, an old
  process whose file a newer one has migrated writes nothing and says why.
- `PRAGMA application_id` marks the file as a meshloop journal. A SQLite file of another
  program is refused before the journal writes anything to it, not even its journal mode.
  What the file is, is read first on a read-only connection: the writer's connection,
  closing as the file's last user, would have checkpointed another program's WAL into its
  file and deleted the WAL (a replication tool that reads that WAL would lose frames). So
  the file and its WAL keep every byte. Two things SQLite still does, as for any program
  that opens the file: a read-only reader may create the empty `-wal` and `-shm` of a WAL
  file that has none, and a file that a crash left with a rollback journal to undo (which a
  read-only connection cannot do) is rolled back by the writer's connection before it is
  checked. The second case is also how a new file whose first writer died in its first
  transaction becomes usable again.
- The file is created with mode 0600, so SQLite gives `-wal` and `-shm` the same mode:
  logs hold prompts and tool output. The writer connects with `mode=rw`, so it can never
  create a missing file itself, with SQLite's default mode 0644. A symbolic link to a file
  that does not exist yet creates that file. Each new folder and the new file are synced
  into their parents, so the names survive a power cut.
- Run ids are stored as TEXT. An id that UTF-8 cannot encode (a lone surrogate) is
  refused with `LogError`: SQLite stores text as UTF-8, and such an id has no UTF-8 form.

Switching a new file to WAL is a write, made while holding a read lock. When another
connection holds the write lock then, SQLite fails the switch at once instead of waiting,
because waiting there could deadlock ("If SQLite determines that invoking the busy handler
could result in a deadlock, it will go ahead and return SQLITE_BUSY"). Two workers that
open a new file together hit this, so the switch is retried until `busy_timeout`. Only the
first switch of a file writes.

### Only SQLite opens the file

Every connection to a WAL database holds SQLite's SHARED lock on the file for as long as it
is open. That lock is what stops another process from taking the file EXCLUSIVE and
deleting the WAL while this process still writes into it: a connection in
`locking_mode=EXCLUSIVE` (a maintenance script, the `sqlite3` shell), or any connection that
closes and believes it is the file's last user. POSIX advisory locks belong to the process
and the file, and the process loses all of them as soon as it closes any descriptor of
that file, even one it opened for a moment
([How to corrupt](https://www.sqlite.org/howtocorrupt.html#posix_close_bug)). SQLite
protects its own descriptors against this; it cannot protect one it did not open.

The first version opened the file itself on every connect, to create it with mode 0600,
and closed it again. A second journal in the same process, or a writer connecting while a
load read, then left the process with no lock at all, though its connections were open
and SQLite believed it held one. What followed, found in review and reproduced:

- On every SQLite version, a connection in `locking_mode=EXCLUSIVE` got in, deleted the
  WAL, and either its own commit or the journal's acknowledged append was lost.
- Before SQLite 3.51 (Ubuntu 24.04 ships 3.45, Debian 12 3.40), an ordinary close in
  another worker deleted the WAL under this process: its acknowledged appends and lease
  renewals became invisible, a third worker took the held run with the same epoch again,
  and the stale holder was not fenced. SQLite 3.51.0 (2025-11-04) brought "improved
  resistance to database corruption caused by an application breaking Posix advisory
  locks using close()", which stops this case but not the one above.

Now the journal opens the file only to create one that does not exist (`O_EXCL`: an
existing file is never opened), and closes that descriptor under a lock that every
`SqliteJournal` of the process holds while it creates a file or opens a connection, so no
connection of the process can have opened the new file before it is closed. Code outside
the journal must follow the same rule (see Limits). The tests show it from another
process, which probes SQLite's lock bytes with `fcntl`: the lock holds after a second
journal's first write, and after a writer connects during a load (first write, after
`close()`, and the retry of a failed write); an `EXCLUSIVE` connection is refused; and on
SQLite before 3.51, another worker's close leaves the WAL of a held run in place, and a
third worker finds the run busy. With the old line put back, all six fail on SQLite
3.43.1, and all but the last (which runs only before 3.51) on 3.53 and 3.55.

## Decision (owner)

> Pending.

## Consequences

- `SqliteJournal(path)` is a drop-in `LeasingJournal`: `Agent(journal=SqliteJournal(...))`
  needs no change in `agent.py`. Every shared test that runs over each kind of journal
  (13 journal tests, 2 durability tests, and 2 agent tests: the replay of a finished run,
  and a crash at each of the 9 writes of a run) and the failure cases of
  `tests/conformance` also run on it, unchanged, from new test files.
- Whoever makes the journal closes it (`close()`, `aclose()`, `async with`). The agent
  does not.
- A worker that lost its run gets `FencedError` from `arun`, and stops. The run goes on
  under its new holder, and `aget` and `load` still read it.
- Every run of a machine is in one file, with `-wal` and `-shm` beside it while it is open.
  It is inspectable with the `sqlite3` shell, read-only.
- `FencedError` belongs in `errors.py` with the other errors, and `SqliteJournal` and
  `FencedError` in the package's exports. Those files belong to the lead, so the module
  defines `FencedError` for now, and the move is listed for the merge.

## Measurements

`examples/journal_sqlite_bench.py`, on an Apple Silicon Mac with its internal SSD (APFS).
A run of 10,000 records (a `run_started`, then `tool_started` and `tool_finished` records
of about 150 and 400 bytes), appended one after another under a lease; then 8 runs of
1,250 records appended at the same time through one journal; then the run loaded back.

| Setup | appends/s | p50 | p99 | 8 runs at once | 1st load | load |
|---|---|---|---|---|---|---|
| SQLite, Python 3.14.6, SQLite 3.53.4 | 8,011 / 8,994 | 0.10 ms | 0.26-0.35 ms | 10,981 / 12,512 /s | 66-73 ms | 50-52 ms |
| JSONL, same | 9,077 / 6,877 | 0.10-0.13 ms | 0.26-0.38 ms | 13,352 / 8,778 /s | 45-47 ms | 47-49 ms |
| SQLite, Python 3.11.18, pydantic 2.7.0, SQLite 3.55.0 | 8,419 | 0.11 ms | 0.27 ms | 14,324 /s | 39 ms | 62 ms |
| SQLite, `full_fsync=True`, 1,000 records | 273 | 3.9 ms | 5.1 ms | 270 /s | 8 ms | 5 ms |
| JSONL, `full_fsync=True`, 1,000 records | 273 | 3.9 ms | 5.0 ms | 331 /s | 4 ms | 4 ms |

What the numbers say:

- An append costs what the disk's sync costs. A Mac's plain `fsync` does not flush the
  drive's cache, which is why it is fast; `F_FULLFSYNC` does, at about 3.9 ms a commit.
  On any machine, run the script on the disk the journal will use.
- SQLite keeps pace with one file per run, so the extra WAL sync of `FULL` is affordable.
- A load of 10,000 records takes about 50 ms, 5 microseconds a record. The query takes
  about 6 ms of it; `json.loads` about 12 ms and pydantic's validation about 20 ms, the
  same work `JsonlJournal` does for each line.
- Runs at the same time do not add up: eight runs at once get about 1.3 times the appends
  of one, not 8 times, because one writer thread makes one sync per commit.

## Limits

- **One machine.** WAL needs memory shared by every process that opens the file, so the
  file must be on a local disk; SQLite's WAL does not work over a network file system.
  Several machines need a database server with the same lease table and the same check in
  every write.
- **The fence guards the log, not the world.** A worker frozen in the middle of a tool
  call can finish that call when it wakes up. Its result is never recorded. The new
  holder sees a `tool_started` without a `tool_finished` and treats it as an unknown
  outcome (a person decides), or retries with the same idempotency key. Only a receiving
  system that honours the key closes this gap.
- **Only SQLite may open the file, in any process that has a journal open on it.** Code
  in such a process that opens the database file itself and closes it (`Path.read_bytes`,
  `shutil.copy`, `open()`) drops the process's SQLite locks on it at that moment: the
  failure described in "Only SQLite opens the file". Copy a journal with SQLite's backup
  API (`sqlite3.Connection.backup`) or `VACUUM INTO`. Another process may read the bytes,
  since a close there drops only that process's own locks.
- **A frozen commit blocks the file.** A process stopped while it holds SQLite's write
  lock, inside a commit, blocks every writer of the file: they wait `busy_timeout`, then
  fail with `LogError`, and their retries work once it moves. A commit takes a tenth of a
  millisecond here (4 ms with `F_FULLFSYNC`), so the window is small; a process frozen
  between writes blocks nobody.
- **Renewals wait behind appends.** One writer thread does both, so a renewal waits for the
  appends queued before it, and each of those may wait `busy_timeout` for another process.
  Other processes holding the file's write lock for most of `lease_ttl` can cost a journal
  its leases; it is then fenced, which is safe.
- **Readers with fewer rights.** `load` creates `-wal` and `-shm` when no writer is
  connected (see Threads), so a reader that may not create files in the folder reads only
  while a writer is connected. A reader running as another user that creates them owns
  them, and the writer may then be unable to write them: run readers as the writer's user.
- **No group commit.** Each append is its own transaction and sync, so many runs at once
  share one disk's sync rate.
- **An unacknowledged record can survive a crash.** A writer killed after its commit
  reached the operating system, but before the sync returned, leaves a record that no
  caller was told about, and the next opener may find it. So a crash leaves every
  acknowledged record and at most one more. That is the same as a crash just after the
  append returned: nothing acted on the record yet, and a `tool_started` without a result
  is an unknown outcome when the run resumes.
- **A blocked event loop loses its runs.** Renewals are asyncio tasks. Sync code that
  blocks the loop for longer than `lease_ttl` lets the lease run out; another worker may
  take the run, and this one is fenced. Safe, but surprising, so keep `lease_ttl` well
  above the longest blocking call.
- **Renewals are writes.** Each held lease costs one transaction every `renew_every`
  (10 s by default): 1,000 runs held at once would add 100 commits a second. Fine for tens
  or hundreds of runs per machine. Beyond that, one lease per worker, covering its runs,
  would be the next design.
- **Rows stay.** Lease rows are never deleted, so epochs never repeat: one small row for
  every run ever leased. Deleting old runs is left for later, and must keep the lease row.
- **Records do not say which epoch wrote them.** The check happens at write time. Storing
  the epoch per record, for audits, would be a layout 2.
- **The dead-holder shortcut is narrow.** It needs the holder in this process's PID space
  on Linux or macOS. On Windows (`os.kill(pid, 0)` would end the process there), on other
  POSIX systems (FreeBSD jails hide pids too), on Linux without a readable `/proc`, and for
  a worker in another container on the same host, a crashed worker's runs wait for
  `lease_ttl`.
- **`fork()`.** A journal used before a fork starts over in the child, with new threads and
  no leases. Forking while a journal is writing is not supported.
- **The file is trusted.** `load` checks that a run's records are whole and in order, and
  refuses what it cannot read exactly. It cannot tell an edit made by a person with write
  access to the file from a real record.
