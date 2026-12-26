# 0003: A SQLite journal with fenced leases

- Status: proposed
- Date: 2026-12-24
- Updated: 2026-12-25, for the journal rules of the fix round (`StorageError`, the strict
  reader, `full_fsync` on macOS, files the journal did not make, attempt ids)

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
   writes `tool_started` at seq 3, sends the email, and finishes the run.
3. A wakes up and appends its `tool_started` at seq 3. `decide()` is pure, so A's event
   equals B's field for field: same call id, same idempotency key.

The journal's seq rule takes an identical event at a taken seq for a harmless retry, so
the append "succeeds" and A sends the email a second time.

Since the fix round, the agent puts a random `attempt_id` in every `tool_started` and
`model_requested` (CHAOS-1), so in step 3 A's record differs from B's, and the seq rule
refuses it as a conflict. That is a second guard, not the answer, for two reasons. It works
only when the new holder has already written that seq: if A wakes first (B has taken the
run but not yet written its `tool_started`), A's record is the first at its seq, it lands,
and A, which holds no lease, sends the email; B then fails with a conflict, and the wrong
worker drove the run. And it holds only for writers that make each start unique: a log
written before attempt ids (`attempt_id` is `""` there), or another driver of the
`Journal` protocol, writes identical records again. The tests run both stories with the
fence switched off: with the attempt ids made equal, the email goes out twice
(`test_without_the_fence_only_the_attempt_id_stands_between_the_workers`); with A waking
first, A sends and B fails
(`test_without_the_fence_a_stale_worker_that_wakes_first_takes_the_run_from_its_holder`).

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

**E. Expiring leases, with the seq rule (and the agent's random attempt ids) as the
fence.** A different record at a taken seq is already refused, so a stale writer usually
fails. But not always: an identical `tool_started` passes, and a stale writer that reaches
a seq before the new holder does writes it. Rejected, and kept as the mutation tests that
prove the fence in A matters.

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
- `FencedError` is a subclass of `LogError`, and not of `StorageError`: retrying a fenced
  write fails the same way. Callers that catch `LogError` keep working, and a caller that
  wants to tell "you lost the run" apart can.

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
measured below.

On macOS a plain `fsync` hands the data to the drive, which may keep it in its own cache,
and a power cut then loses an acknowledged write. `full_fsync` (SQLite's `PRAGMA fullfsync`
and `checkpoint_fullfsync`) makes every commit `F_FULLFSYNC`, which empties that cache. It
is on by default on macOS, as in `JsonlJournal` since the fix round (JOURNAL-5); SQLite's
own default is off. It costs about 4 ms a commit (see Measurements); `full_fsync=False`
trades that for speed where losing the last writes to a power cut is acceptable. Elsewhere
it changes nothing. A file system that cannot do `F_FULLFSYNC` gets a plain `fsync`, from
SQLite for its files and from the journal for the folders it syncs.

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
connected, and otherwise gets a `StorageError` that says so. The alternative, SQLite's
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
        crc INTEGER,  -- layout 2; NULL for a record written before it
        PRIMARY KEY (run_id, seq))
leases(...)  WITHOUT ROWID
```

(Abridged: `_MIGRATIONS` in the module has the exact statements, with `NOT NULL` on every
column but `at`, `holder` and `crc`.)

- The table layout has its own version, separate from `Record.v`. `_MIGRATIONS[n - 1]`
  turns layout `n - 1` into `n`. A writer runs the missing steps and records the new
  version in one transaction, and SQLite's DDL is transactional, so a crash during a
  migration leaves the old layout whole.
- `load` never migrates, because it only reads. A newer meshloop keeps one load query per
  older layout it may still meet.
- Every write transaction checks the layout first. During a rolling deploy, an old
  process whose file a newer one has migrated writes nothing and says why. It cannot read
  the file either, so stop the old workers of a file before a new one writes to it.
- A change of the layout is a forward migration, tested from the version before it: with
  the migration comes `tests/sdk/data/golden-sqlite-layout-<n>.sql`, a file that the last
  version before it wrote, and `test_journal_damage.py` requires one for every layout
  before the newest, reads it, migrates it with a first write and finishes its open run
  (default taken 2026-12-26, owner to confirm). There is no migration back.
- **Layout 2 (2026-12-26, L-J1a): a checksum per record.** `crc` is a CRC-32 of the run id,
  seq, version and time, and the event's text. Before it, 1 load in 20 after one flipped
  bit in a small file gave a record with another text or time, with no error; since, none
  of 19,896 does. The run id and seq are in it because a damaged index can hand a row to
  another run. Adding a nullable column changes no row, so the migration is quick on any
  file, and the rows of layout 1 keep NULL: a checksum made now would vouch for damage that
  is already there. Once a run has a row with a checksum, a later row without one is a
  `LogError`. CRC-32 finds accidents, not edits: whoever can write the file can write a
  matching checksum.
- `PRAGMA application_id` marks the file as a meshloop journal. A SQLite file of another
  program is refused before the journal writes anything to it, not even its journal mode.
  What the file is, is read first on a read-only connection: the writer's connection,
  closing as the file's last user, would have checkpointed another program's WAL into its
  file and deleted the WAL (a replication tool that reads that WAL would lose frames). So
  the file and its WAL keep every byte. Two things SQLite still does, as for any program
  that opens the file: a read-only reader may create the empty `-wal` and `-shm` of a WAL
  file that has none, and a file that a crash left with a rollback journal to undo (which a
  read-only connection cannot do) is rolled back by the writer's connection before it is
  checked, if that rollback journal passes the file checks below. The second case is also
  how a new file whose first writer died in its first transaction becomes usable again. A
  load that meets such a file raises `StorageError`, which names the rollback journal and
  says that the first append or lease of a `SqliteJournal` that has the file to itself
  undoes it.
- The file is created with mode 0600, so SQLite gives `-wal`, `-shm` and `-journal` the
  same mode: logs hold prompts and tool output. New folders are 0700. The writer connects
  with `mode=rw`, so it can never create a missing file itself, with SQLite's default mode
  0644. A symbolic link to a file that does not exist yet creates that file. Each new
  folder and the new file are synced into their parents, so the names survive a power cut;
  a folder sync that fails for real (EIO) fails the write with `StorageError`, and one that
  the file system cannot do at all (EINVAL and the like) is skipped, as in `JsonlJournal`.
- The rules `JsonlJournal` keeps for files it did not make (JOURNAL-2) hold for every file
  SQLite opens, before it opens them: the file, its `-wal` and `-shm`, and `-journal`, the
  rollback journal. SQLite looks for `-journal` at the first read of every new connection,
  and a writer that finds one holding a write that did not finish plays it back into the
  file and deletes it; a new file's switch to WAL also writes one for a moment. Each of
  the four must be a regular file: a FIFO would hang SQLite's open, and a thread cannot be
  stopped. The three beside the file must have one name, on a load too, and the file
  itself for a write, since a hard link planted at a name SQLite opens to write would let
  it write into another file. A write may open all four to write, and a load opens `-wal`
  and `-shm` to write: even a read-only connection opens both read-write (`lsof` shows it)
  and records its reads in `-shm`. A load opens the file and `-journal` only to read, and
  no `-journal` with a second name is one SQLite made. In review, a hard link planted at
  `-shm` had its target overwritten by a load (700 bytes became 32 KB) while the rule
  covered writes only. To write, each file must also belong to this user, and one that
  other users may read is made 0600 first. Breaking a rule is `StorageError`. The journal
  looks with `os.stat` and changes modes with `os.chmod` only, because a descriptor it
  opened and closed would drop the process's SQLite locks (see "Only SQLite opens the
  file"). Unlike `JsonlJournal`, which checks the very file it opened, it therefore sees
  the path as it is just before SQLite opens it (see Limits).
- `-journal` was left out of those checks until the second review, which showed what that
  cost. A FIFO there hung `load` and `append`. A hot rollback journal planted there by
  someone who may only create files in the folder (built from a log of its own, with a
  forged record at seq 1) was played back by the journal's own writer, which then appended
  after the forged record; the owner rule did not stop it, since nothing looked at that
  name. The planter needs no race and never opens the database. Now an append or a lease
  refuses a `-journal` of another user before SQLite opens anything. A load may not play a
  rollback journal back: while a hot one is there, it raises `StorageError`, and it never
  returns the journal's pages. A rollback journal of this user is still played back: this
  user could write the file anyway, and the recovery of a new file whose first writer
  died needs it. A crash leaves one only before the file is in WAL mode. One that appears
  beside a file in use waits for a `SqliteJournal` that has the file to itself: a writer
  already connected never looks for `-journal` again, and its shared lock stops another
  from undoing it, so until then loads fail and other journals' writes fail as busy, both
  with `StorageError`.
- Unlike `JsonlJournal`'s logs, the path may be a symbolic link: the file is one the
  deployment names. The checks look where SQLite looks. On POSIX, SQLite resolves the links
  in the database's path and keeps `-wal`, `-shm` and `-journal` beside the file the path
  names, so the names checked are the ones beside that file, not beside the link, and so
  are the names an error message gives. (In review, a hard link planted beside the target
  let an append write WAL frames into another file while the check looked beside the link.
  SQLite on Windows does not resolve links, and neither does the check there.) SQLite never
  follows a link at `-wal`, `-shm` or `-journal` (it opens them with `O_NOFOLLOW`). The
  check does not follow one either: it refuses it, so no mode is changed through it.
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

### Errors and the reader

The `Journal` protocol (fix round, JOURNAL-12) separates two kinds of failure:

- **`StorageError`** (a `LogError`): the storage failed, and a retry once the cause is fixed
  is safe. Its `__cause__` is the `OSError` or `sqlite3.Error`. Every `OSError` is one, and
  so is every SQLite error whose primary result code means the storage: `PERM`, `ABORT`,
  `BUSY` and `LOCKED` (another process's lock held past `busy_timeout`), `NOMEM`,
  `READONLY` (a file or folder this process may not write), `INTERRUPT`, `IOERR`, `FULL`,
  `CANTOPEN`, `PROTOCOL`, `SCHEMA`, `NOLFS`, `AUTH`. A write is rolled back before it is
  raised.
- **A plain `LogError`**: the log cannot be used as it is, and a person must look. Any other
  SQLite code (`CORRUPT`, `NOTADB`, a missing table), a file of another program, a layout
  newer than this meshloop knows, a record that does not read back exactly, a hole in a run.

`load` parses every row with `events.load_record`, the strict reader of every journal: a
value of the wrong JSON type (`"turn": "1"`, `"cache_safe": "yes"`) or a `v` other than 1 is
refused, never converted. The row's columns and its event's text are put into one JSON line
for it. The event's text is first checked to be exactly one JSON object: text that closes the
object and goes on (`}, "event": {...}`) would add a second key to the line, and JSON parsers
differ in which of two keys they keep (pydantic 2.7 keeps the first, 2.14 the last). A
column of the wrong type is refused too: SQLite keeps `'two'` in an INTEGER column as text.

A write is refused when its record would not read back as it was given (JOURNAL-11), as in
`JsonlJournal`: a `v` other than 1, an integer too long for JSON's reader (pydantic writes
any length; `json` reads up to 4,300 digits), a NaN, which JSON stores as `null`. Each row is
read back with the same reader before the transaction starts.

The version 1 golden logs (`tests/sdk/data`, JOURNAL-8) load through `JsonlJournal`, are
stored in SQLite under their own run ids, and load back record for record, fold to the same
ending, and take every record again as a retry; rows that leave out every key with a
default load to the same records.

## Decision (owner)

> Pending.

## Consequences

- `SqliteJournal(path)` is a drop-in `LeasingJournal`: `Agent(journal=SqliteJournal(...))`
  needs no change in `agent.py`. Every shared test that runs over each kind of journal runs
  on it, unchanged. Before the merge, the module's own files take them over (13 journal
  tests, 2 durability tests, 2 agent tests and 2 conformance cases). At the merge, "sqlite"
  joins the journal fixtures of `test_journal_events.py`, `test_durability.py`,
  `test_agent.py` and `tests/conformance/test_conformance.py`, which adds two tests the
  fix round wrote since (14 journal tests, 3 durability tests), and the 19 copies go. A test
  in the module's file then checks that each of the four fixtures still has its "sqlite"
  param, because a fixture that lost it would drop SQLite from those tests with every test
  still passing.
- Whoever makes the journal closes it (`close()`, `aclose()`, `async with`). The agent
  does not.
- A worker that lost its run gets `FencedError` from `arun`, and stops. The run goes on
  under its new holder, and `aget` and `load` still read it.
- Every run of a machine is in one file, with `-wal` and `-shm` beside it while it is open.
  It is inspectable with the `sqlite3` shell, read-only.
- `FencedError` belongs in `errors.py` with the other errors, and `SqliteJournal` and
  `FencedError` in the package's exports (62 names, then 64). Those files belong to the
  lead, so the module defines `FencedError` for now, and the move is listed for the merge:
  `meshloop.journal_sqlite.FencedError` stays importable, the same class. The package
  imports `SqliteJournal` on first use, so `import meshloop` still works on a Python built
  without `sqlite3`; type checkers see a plain import. `from meshloop import *` does need
  `sqlite3`, because `SqliteJournal` is one of the names in `__all__` it imports.
- Not done yet: at the merge, `FencedError` moved to `errors.py`, but the two exports (and
  the import on first use) wait for the owner, because the test that pins `__all__` is in
  the frozen `tests/sdk/test_shared_shapes.py`. Until then `__all__` keeps its 62 names,
  `SqliteJournal` is imported from `meshloop.journal_sqlite`, and `FencedError` from
  `meshloop.errors`.

## Measurements

`examples/journal_sqlite_bench.py`, on an Apple Silicon Mac with its internal SSD (APFS),
re-run on 2026-12-25 with the fix round's defaults. A run of records (a `run_started`, then
`tool_started` records with a random attempt id and `tool_finished` records, of about 190
and 400 bytes), appended one after another under a lease; then 8 runs appended at the same
time through one journal; then the run loaded back. Each journal runs with its own default
(on macOS, `F_FULLFSYNC` at every commit) unless `--no-full-fsync` says otherwise. Other
test suites were running on the machine (load average 3 to 4.6 on 12 cores), so the plain
`fsync` rows, which time the disk's cache, vary run to run; ranges are two runs.

| Setup | appends/s | p50 | p99 | 8 runs at once | 1st load | load |
|---|---|---|---|---|---|---|
| SQLite, the default (`F_FULLFSYNC`), 1,000 records, Python 3.14.6, SQLite 3.53.4 | 196 | 3.98 ms | 14.8 ms | 241 /s | 14 ms | 7 ms |
| JSONL, the default (`F_FULLFSYNC`), same | 265 | 3.96 ms | 5.1 ms | 309 /s | 6 ms | 4 ms |
| SQLite, the default, 1,000 records, Python 3.11.18, SQLite 3.55.0 (pydantic 2.14 / 2.7.0) | 248 / 164 | 3.98 / 4.14 ms | 8.0 / 14.1 ms | 265 / 169 /s | 13 / 17 ms | 7 / 12 ms |
| JSONL, the default, same | 211 / 183 | 4.01 / 4.08 ms | 8.3 / 12.0 ms | 294 / 305 /s | 5 ms | 4-5 ms |
| SQLite, `--no-full-fsync`, 10,000 records, Python 3.14.6, SQLite 3.53.4 | 5,855-9,696 | 0.10-0.11 ms | 0.21-2.5 ms | 6,746-13,016 /s | 70-73 ms | 73-79 ms |
| JSONL, `--no-full-fsync`, same | 2,128-9,201 | 0.10-0.12 ms | 0.19-4.0 ms | 4,323-7,147 /s | 44-45 ms | 46 ms |
| SQLite, `--no-full-fsync`, 10,000 records, Python 3.11.18, pydantic 2.7.0, SQLite 3.55.0 | 2,874-6,864 | 0.10-0.11 ms | 0.46-5.6 ms | 10,499-11,969 /s | 64-67 ms | 85-90 ms |
| JSONL, `--no-full-fsync`, same | 8,649-9,496 | 0.10 ms | 0.20-0.22 ms | 11,995-12,688 /s | 59-62 ms | 63-65 ms |

The table of 2026-12-24 (wave 1, before the fix round) had SQLite at 8,011-8,994 appends/s
with a plain `fsync` and a load of 10,000 records in 50-52 ms, and both journals at 273
appends/s with `F_FULLFSYNC`.

What the numbers say:

- An append costs what the disk's sync costs. A Mac's plain `fsync` does not flush the
  drive's cache, which is why it is fast; `F_FULLFSYNC` does, at about 4 ms a commit, and
  that is now what both journals do by default on macOS: about 200 to 260 appends a second
  from one run. On any machine, run the script on the disk the journal will use.
- SQLite keeps pace with one file per run, so the extra WAL sync of `FULL` is affordable.
- Runs at the same time do not add up for SQLite: one writer thread makes one sync per
  commit, so 8 runs at once get about the appends of one (241-265 /s with `F_FULLFSYNC`),
  where `JsonlJournal` syncs four runs' files at once (about 300 /s). Group commit would be
  the next step (see Limits).
- A load of 10,000 records takes 70 to 90 ms, up from 50: the strict reader parses each row
  three times (the event's text once, to check that it is one JSON object, then the line
  twice inside `load_record`: `json` for the version, pydantic for the record), where wave 1
  parsed the event once and validated a dict. Timed alone, the parse of 10,000 rows takes
  62 ms against 32 ms before (72 against 37 on Python 3.11). That is about 6 microseconds a
  record, under a millisecond for a run of a hundred records, and the price of one reader
  for every journal.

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
  fail with `StorageError`, and their retries work once it moves. A commit takes about 4 ms
  here with `F_FULLFSYNC` (the default on macOS), a tenth of a millisecond without, so the
  window is small; a process frozen between writes blocks nobody.
- **Renewals wait behind appends.** One writer thread does both, so a renewal waits for the
  appends queued before it, and each of those may wait `busy_timeout` for another process.
  Other processes holding the file's write lock for most of `lease_ttl` can cost a journal
  its leases; it is then fenced, which is safe.
- **Readers with fewer rights.** `load` creates `-wal` and `-shm` when no writer is
  connected (see Threads), so a reader that may not create files in the folder reads only
  while a writer is connected. A reader running as another user that creates them owns
  them, and the writer then refuses them (`StorageError`, "belongs to another user"): run
  readers as the writer's user. SQLite gives the two files the database file's mode, so a
  read of a file made read-only (0400) leaves a `-wal` and `-shm` of mode 0400, which a
  writer cannot use after the file is made writable again: make them 0600 too, or remove
  them while no process has the file open.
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
  the epoch per record, for audits, would be a layout 3.
- **The dead-holder shortcut is narrow.** It needs the holder in this process's PID space
  on Linux or macOS. On Windows (`os.kill(pid, 0)` would end the process there), on other
  POSIX systems (FreeBSD jails hide pids too), on Linux without a readable `/proc`, and for
  a worker in another container on the same host, a crashed worker's runs wait for
  `lease_ttl`.
- **`fork()`.** A journal used before a fork starts over in the child, with new threads and
  no leases. Forking while a journal is writing is not supported.
- **The file is trusted.** `load` checks that a run's records are whole and in order, and
  refuses what it cannot read exactly. It cannot tell an edit made by a person with write
  access to the file from a real record (a checksum finds accidents only). Damage in the
  index can hide a run's last records, even all of them: the run then reads as it stood
  earlier, as after a crash, and resumes from there. An event whose text holds
  the same key twice is read by the JSON parser's rule for that, as in `JsonlJournal`.
- **The file checks see the path, not the open file.** The regular-file, one-name and owner
  checks run with `os.stat` just before SQLite opens the file, since the journal may not
  open it itself. Someone who can write to the folder and swaps the file in between is not
  seen; `JsonlJournal`, which checks the descriptor it opened, has no such window. Keep the
  journal's folder writable by its user only (new folders are 0700).
- **A folder whose sync failed is not synced again.** When a new folder's name could not be
  synced into its parent (EIO), the write fails, and the retry finds the folder there and
  syncs only the file's own folder, as `JsonlJournal` does. A power cut before the parent
  is synced by something else can still lose the folder's name.
