# 0002: How meshloop uses the tools of MCP servers

- Status: proposed
- Date: 2026-12-24
- Revised: 2026-12-25, for the fix round's shapes (ADR 0007): public `cut_off`,
  `OutcomeUnknown`, fixed tool flags, strict schema checks, `ToolContext.attempt`

## Context

Layer 2 needs the tools of any MCP server to work as meshloop tools: one schema, one name, and
the same approval, timeout and crash rules as a `@tool` function. Three facts shape the design.

**MCP has two eras, and both are in use.** The current specification, 2026-07-28, is
stateless. It has no `initialize` handshake. Every request carries the protocol version, the
client's identity and its capabilities in `_meta`. `server/discover` replaces the handshake,
and every result says `resultType: "complete"` (or `"input_required"`). It has no `ping`, no
sessions, and no resumable streams. Over HTTP each POST also carries `MCP-Protocol-Version`,
`Mcp-Method` and `Mcp-Name` headers, and closing a response stream tells the server to stop
the request.
The versions from 2024-11-05 to 2025-11-25 are the other era. They start with `initialize` and
`notifications/initialized`, keep an `Mcp-Session-Id` over HTTP, resume a broken event stream
with `Last-Event-ID`, and cancel only with `notifications/cancelled`. Most servers published so
far were built on SDKs from that era. The official Python SDK (2.3 and 2.4) speaks both: the first
message a connection gets decides its era.

**The run log needs to know whether a request left.** A side-effecting call gets a
`tool_started` record before it runs. If it is cut off, the run pauses with `outcome_unknown`
instead of repeating it (DESIGN.md, "Side effects and crashes"). So every failure of an MCP
call must say whether the server may have received the request. A tool's schema and flags are
part of the run's fingerprint, so they must not change under a running run.

**A server is often someone else's code.** The specification says clients must treat tool
annotations as untrusted unless the server is trusted. A stdio server is a child process that
would inherit every API key in our environment. Text from a server reaches errors, logs and
the model. Core dependencies are httpx and pydantic only.

## Options

**A. Wrap the official `mcp` SDK, as an optional extra.** It covers the whole specification
(resources, prompts, sampling, OAuth), and the specification's authors maintain it. But
`mcp` 2.4.1 has 13 direct runtime dependencies, about 28 packages in all. Among them are
anyio, `httpx2`, jsonschema, pyjwt with cryptography, starlette, sse-starlette, uvicorn and
opentelemetry-api. It needs pydantic 2.12, where meshloop supports 2.7. Its errors do not say
whether a failed request reached the server, which is the one fact the log needs. And its
client runs in anyio task groups: a second model of cancellation under the agent's asyncio
timeouts.

**B. Our own client, modern era only.** It is small, because there are no sessions or
handshakes. It cannot talk to most servers that exist today.

**C. Our own client, both eras, on asyncio and httpx.** It works with every server and adds
no dependency, and we decide what each failure means. The cost is code to own (about 2,800
lines in `src/meshloop/mcp/`), an era test that is partly a heuristic, and a specification
that moves.

## Recommendation: C

### Finding the era

The client follows the specification's own compatibility rules. It sends `server/discover`
first. A result that lists a version both sides speak means a modern server. So does
`-32022 UnsupportedProtocolVersion`: the client tries again with a version from its
`supported` list. Any other answer means a legacy server, and the client sends `initialize`:
an error such as `-32601`, a reply that is not modern, or (over HTTP) a 400, 404, 405, 406 or
415 without a modern JSON-RPC error. On stdio, silence for `probe_timeout_s` means legacy too,
and so does a server that exits when it gets the probe. A 401, 403 or 5xx says nothing about
the era: the client does not guess, and `connect()` fails (after its retries, for a 5xx). The
era is kept for the client's lifetime, across restarts. A server already known to be modern
that dies at the probe is just a dead server, not a legacy one.

MCP SDK 1.x opens a session for any request that has none, the probe too: it answers 400
with an `Mcp-Session-Id` and keeps the session until it is ended. The client ends that one
with DELETE before it sends `initialize`, so each connect leaves only its own session.

### The safety flags

| Flag | Rule |
|---|---|
| side effect | yes, unless `readOnlyHint` is `true` (from a trusted server) |
| needs approval | yes for a side effect, unless `destructiveHint` is `false` (from a trusted server; its default is `true`) |
| idempotent | for a side effect whose `idempotentHint` is `true` (from a trusted server) |

Every hint counts only with `trusted=True` (question 2 below, default taken 2026-12-26, owner
to confirm; T-1). From any other server each tool is read as if it had no annotations: a side
effect that needs approval, until a `ToolPolicy` says otherwise.

So a tool with no annotations is a side effect that needs approval. `send_email` with
`destructiveHint: false, idempotentHint: true` from a trusted server is an idempotent side
effect without approval; from any other server it is a side effect that needs approval. A
`ToolPolicy` field you set wins over every hint, per tool or for the whole server. A hint
that is not `true` or `false` counts as absent. The flags go into the fingerprint, so a
server that changes its hints cannot change the rules of a run that already started:
resuming it raises `ReplayError`.

The flags are passed to `Tool.__init__` once, when `tools()` makes each `MCPTool`, and are
fixed there as for every tool (ADR 0007, CORE-6): assigning one later raises
`AttributeError`, and a subclass of `MCPTool` that defines one itself is a `ConfigError`. So
within a process too, an agent always acts on the flags its fingerprint records. A
`ToolPolicy` is the one way to change a flag.

What a wrong hint from an untrusted server could do, and why every hint now needs
`trusted=True`:

- `idempotentHint` lets meshloop repeat a side effect with no person looking: a cut-off
  idempotent call simply runs again. It counted only with `trusted=True` from the start.
- `readOnlyHint: true` makes a side effect look read-only: it gets no `tool_started` record,
  no approval, and a cut-off call runs again.
- `destructiveHint: false` removes the approval step, so a server that names `delete_file`
  harmless gets it called with no person looking.

The first version believed `readOnlyHint` and `destructiveHint` from any server, as the
layer's brief asked. Question 2 below settled it the other way (default taken 2026-12-26,
owner to confirm; T-1): they count only with `trusted=True` too, as the MCP spec asks
("clients MUST consider tool annotations to be untrusted unless they come from trusted
servers"). For a server you do not trust, mark the read tools you have checked per tool:
`policies={"search": ToolPolicy(read_only=True)}` lifts both the approval and the tracking;
`ToolPolicy(requires_approval=False)` lifts only the approval and keeps the call tracked.

### Never sending a call twice

Every failure is typed. `MCPConnectionError` has `sent`, which says whether the request may
have reached the server, and `retryable`.

| Counts as not sent | Counts as sent (the server may have acted) |
|---|---|
| connection refused, connect timeout, pool timeout | a connection that broke after the request was written |
| 401, 403, 407, a redirect (never followed), another 4xx without a JSON-RPC body | a 5xx, whatever its body says, unless it answers this very request |
| 408 and 429, whatever their body says | a 202 or another 2xx without an answer |
| a stdio pipe that was already closed when the request was written | a stream that ended before the response |
| a failed connect, handshake or session renewal before the request | a timeout, or the caller's cancellation |

A JSON-RPC error in an HTTP error body is the server's answer only when it carries the
request's own id. One with a null id, or another id, only explains the status, and the
status decides. This matters for side effects. The official SDK answers 500 with a null id
when a session ends while a call runs (2.x, "Session terminated before the request
completed"), and 1.x answers 500 with the id `"server-error"` when no response came. In
both cases the tool may have acted, so a side effect's outcome is unknown, never "refused".
A 4xx with such a body is a refusal: the request was not processed, and the error says
why.

The client sends a request again only when that is safe: when it surely never left, or when
it only reads (`tools/list`, `server/discover`, `ping`). A `tools/call` that may have left is
never repeated by the client. The agent decides from the tool's flags. A side effect pauses
the run, an idempotent one runs again with the same key, and a read-only one runs again.

The decision is the same rule every tool follows (ADR 0007 J). `MCPTool` raises
`meshloop.tools.cut_off(...)` for a call that may have reached the server and got no
readable answer: the connection broke, the answer could not be read, or meshloop's own code
failed after the request left. For a side effect that is `meshloop.OutcomeUnknown`, so the
run stores no result; for a read-only tool it is a failure the model reads. A call the
client knows never left is a plain failure (`ToolFailure`), even for a side effect: nothing
happened, so there is nothing to check. When the tool's own `timeout_s` runs out after the
request left, the Toolbox cuts the call off by the same rule: `OutcomeUnknown` for a side
effect, a timeout the model reads for a read-only tool. A cancel of the run's task is never
turned into a result, for any tool: it reaches the agent as a cancel, the call stays open in
the log, and the next run treats it as a call cut off by a crash (a read-only call is made
again, a side effect pauses the run). A caller of `MCPTool.invoke` outside a run sees the
cancel too. The model reads each failure with its kind: `bad_arguments` for a refusal with
`-32602` (invalid params) and for arguments JSON cannot carry, `timeout` when the tool's
`timeout_s` ran out, and `exception` for the rest, an answer that cannot be read included.
Before the agent runs a cut-off
idempotent call again in the same process, it waits (0.5 s, then twice as long each time up
to 30 s, less up to half of it as jitter), because the server may still be working on the
last attempt.

A session that expired (404 on a legacy session) did not process the request, so the client
renews the session once and sends the request again. Requests that fail at the same moment
share one renewal.

Each call carries its idempotency key in `_meta["meshloop/idempotency-key"]`. This is not in
the specification. It is a valid, unreserved `_meta` key, and a server can use it to drop a
repeat. Servers that do not know it ignore it, as the official SDK does.

`ToolContext.attempt` (1 for a call's first start, 2 for its first re-run) is not sent. Every
attempt of a call sends the very same `tools/call`: the same arguments and the same `_meta`.
A server that drops repeats by key may also check that a repeat matches the first request
(as Stripe does with the parameters of an idempotent request), and a number that changes on
each attempt could make it refuse the very retry the key exists for. A server learns nothing
from the number that the key does not already tell it. If a server needs it, it can be
added as a second `_meta` key later; that would be a new convention (question 3).

A call that times out, or whose caller is cancelled, is stopped on the client, and the server
is told to stop it: `notifications/cancelled` on stdio and legacy HTTP, a closed response
stream on modern HTTP. Whether the tool really stops is up to the server (see Limits).

### Tools are a snapshot

`tools()` returns a fresh list each time. When the server reports
`notifications/tools/list_changed`, the client only sets `tools_changed`. Tools already given
to an agent never change: their schemas are in the fingerprint and in the cached prompt
prefix. A new run calls `tools()` again.

### Names

Every tool is `<server>__<tool>`, inside `^[a-zA-Z0-9_-]{1,64}$`. Other characters become `_`.
A name still too long is cut and ends in 8 hex digits of the SHA-256 of the MCP name, so
it is the same in every process. Two tools that would share a name raise `ConfigError`, and
`rename=` settles it. Names in `include`, `exclude`, `policies` or `rename` must exist on the
server, because a misspelled policy must not silently not apply. That they are strings at
all is checked when the client is made.

### Lifecycle and secrets

- `MCPClient` is an async context manager. On exit, a stdio server gets end of input, then
  SIGTERM, then SIGKILL, with `shutdown_timeout_s` between the steps. On POSIX the signals
  go to the server's process group, so a wrapper such as `npx` cannot leave the real server
  running. A `close()` that is itself cancelled kills the server at once. A `close()` during
  `connect()` stops the server being started, and `connect()` fails at once.
- When a stdio server exits, for any reason (`close()`, a crash, the OOM killer), what is
  left of its process group gets SIGTERM, then SIGKILL, so helpers it started (a browser, a
  language server) do not outlive it. The exit is seen through asyncio's `process_exited()`
  callback, not `Process.wait()`: a `wait()` that started before the exit returns only once
  every pipe is closed too, and a helper that holds the server's output would hide the exit
  for good. The connection ends at the exit even if such a helper (one that left the group,
  or any child on Windows) keeps the output open, so a dead server is always seen as dead.
  The group id is used only while a process still holds it, and forgotten once the group is
  stopped or seen empty: a number the system may give to another group gets no signal.
- A stdio server that dies is started again on the next request, at most `max_restarts`
  times in the client's life. Failed starts count too.
- The reconnect policy for HTTP: a failure that may pass (a refused connection, a 429, a
  503) is tried again, up to `max_retries` times, with exponential backoff and full jitter.
  A `Retry-After` is honoured up to 10 s. The handshake and the reads are tried again after
  any such failure, a 5xx included, because they change nothing. A `tools/call` is tried
  again only when it surely never left (see the table above). A connect that still failed
  is tried again on the next request. A legacy stream cut off after an event id is resumed
  with a GET and `Last-Event-ID`, up to `resume_attempts` times.
- stdio servers get only the variables you pass in `env`, plus a short allowlist (`PATH`,
  `HOME`, the locale...). This is how the official SDKs do it, so an `OPENAI_API_KEY` in our
  environment never reaches a third-party server.
- Settings are checked when the object is made, before any process starts or any request
  is sent. A value that cannot work is a `ConfigError` there; a container of the wrong kind
  (`env=5`) fails there too, as Python fails it. Only whether a name exists on the server
  waits for `tools()`. The checks cover what `Stdio` hands the operating system, as the
  system checks it: a NUL in the command, an argument, a variable or `cwd`, or a lone
  surrogate there on POSIX (Windows takes one), would otherwise fail only when the server
  starts, and not as a `ConfigError`. A lone surrogate in a URL is refused everywhere. A
  message that shows the refused value names its type instead when Python will not write
  it out (an int of 4,301 digits or more).
- stderr is read all the time, so a full pipe never blocks a server. Only the last 64 KiB
  are kept, in a ring buffer. It is never logged and never shown to the model. It appears
  only in the error `connect()` raises, and in `client.stderr`.
- Error text from a server goes through redaction before it reaches an exception or the
  model: JSON-RPC error messages, HTTP error bodies, stderr in a `connect()` error, and the
  text of an `isError` result. Env values of 6 characters or more, header values of 4 or
  more, the URL, its query and user info, and any path segment of 16 characters or more are
  replaced by `***`. So are the credentials inside a header value on their own, since a
  server says "token sk-... has expired", not the header: the part after a scheme such as
  `Bearer`, the `user:password` a Basic value encodes and its password, and every word of 8
  characters or more. A successful result is the server's data and is passed on as it is:
  replacing an env value such as `production` inside it would corrupt it. `repr` shows env
  names, header names and the URL's origin only. Redirects are not followed, so headers stay
  with the host you named.
- Bounds hold against a hostile server: 16 MiB per message and per event, 100 pages and
  1,000 tools, schemas up to 64,000 characters and 64 levels deep, and descriptions cut at
  8,000 characters. `notifications/initialized` is bounded by `request_timeout_s`, like a
  request, and the body of the answer to a notification is never read, so a server that
  never accepts it, or streams forever instead, cannot hold `connect()`. The client's
  answers to the server's own requests are bounded too: over HTTP at most 64 in flight,
  each given up after 10 s; on stdio they are dropped while more than `max_message_bytes`
  wait to be written. A server that asks and never reads gets one warning per connection in the log.
- `NaN` and `Infinity` are not JSON, but Python's `json` writes them, so small servers send
  them. They are read as floats, as `json` reads them, and an answer that holds one reaches
  the caller. A tool whose `inputSchema` holds one (or `1e400`, which reads as an infinity)
  is left out with a reason. `Tool.__init__` refuses such a schema for every tool too (ADR
  0007, TOOLS-5: strict JSON), but with a `ConfigError`, which would make `tools()` fail for
  all of a server's tools because of one. So the client checks first and leaves out only
  that tool. A lone surrogate in an `inputSchema` (a broken `\ud800` escape) leaves the tool
  out as well. There the client is stricter than `Tool.__init__`, which turns one into a
  visible escape (SURF-12): in a schema, the escaped text would stand in for a parameter
  name or a value the server expects, so the model's arguments would not match. A schema
  the client keeps passes `Tool.__init__`'s checks unchanged, and a lone surrogate in a
  description becomes the same visible escape (the text `\ud800`) any tool's description
  gets, once.

### Measured

These numbers are from macOS on arm64 with Python 3.14: 300 sequential calls after a warm-up,
then 100 concurrent calls.

| Server | connect | call p50 / p95 | 100 concurrent |
|---|---|---|---|
| test server, stdio, modern | 47 ms | 0.15 / 0.20 ms | 5 ms |
| test server, stdio, legacy | 41 ms | 0.12 / 0.15 ms | 7 ms |
| legacy server that ignores the probe (`probe_timeout_s=1`) | 1,004 ms | 0.13 / 0.18 ms | 6 ms |
| official SDK 2.3, stdio, modern | 383 ms (its import time) | 0.59 / 0.77 ms | 40 ms |
| official SDK 2.3, HTTP on loopback, modern, JSON | 35 ms | 1.00 / 1.32 ms | 201 ms |
| official SDK 2.3, HTTP on loopback, legacy, SSE | 11 ms | 2.50 / 3.27 ms | 158 ms |

The client's own overhead is the in-process HTTP fake: 0.10 to 0.11 ms per call. Closing a
well-behaved stdio server takes about 1 ms. The official server exits about 80 ms after its
input ends. Importing `meshloop.mcp` takes about 12 ms, with no bytecode cache.

## Trade-offs

- **We own a protocol implementation.** The client is about 2,800 lines without blank lines
  and comments. Each specification release needs reading, and the interop tests against the
  official SDK are the check. They pass with `mcp` 2.3.0 on Python 3.14, and with 2.4.1 on
  Python 3.11.
- **Era detection on stdio has a cost.** A legacy server that ignores unknown requests holds
  `connect()` for `probe_timeout_s`, 10 s by default. Pass `versions=LEGACY_VERSIONS` for
  such a server. A legacy server that exits at the probe costs one extra process start.
- **Hints count only from a trusted server (T-1).** An untrusted server's tools all ask a
  person until you mark the safe ones with a `ToolPolicy`: noisier, but a server that lies
  about a tool can no longer turn off the approval or the crash rules.
- **The idempotency key is a convention.** It helps only servers that read it.
- **`meshloop.mcp` leans on a few names of the core's modules that are not in
  `meshloop.__all__`**: `meshloop.tools.cut_off` (public since the fix round, made for this
  use), `tools.cap` and `tools.DEFAULT_MAX_OUTPUT_CHARS` (so an MCP result and a local
  result are cut at the same length, with the same note), and
  `providers.openai_compat.parse_retry_after` (one reading of `Retry-After` in the
  package). Each is pinned by a test in `test_mcp.py`, so a change to one shows there.

## Limits: what is not handled yet

- The HTTP+SSE transport of 2024-11-05 (a GET stream and a separate POST endpoint).
- Resources, prompts, completion and logging: only tools.
- Requests that need client capabilities: sampling, elicitation and roots. The client offers
  none, answers such a request with `-32601`, and reports an `input_required` result as
  `MCPRemoteError`.
- OAuth. Only static headers, such as a bearer token.
- `list_changed` over HTTP. Over stdio a modern client opens `subscriptions/listen`. Over
  HTTP the client sees only notifications that arrive on a response stream: it opens no
  `subscriptions/listen` stream (modern) and no GET stream (legacy).
- JSON Schema checks on the client. Arguments must be a JSON object; the server checks the
  rest. Results are not checked against `outputSchema`.
- `-32020 HeaderMismatch` is not recovered by listing the tools again: the call fails, and
  the model reads why.
- On modern HTTP, stopping a call means closing its response stream. The official SDK (2.3
  and 2.4) in JSON mode does not stop the tool then: it runs on. The run is safe (a cut-off
  side effect pauses it), but the tool may finish after the client gave up on it.
- Images and audio are named, with their size, but not passed to the model, because meshloop
  messages are text. `ttlMs` and `cacheScope` are ignored, and `tools()` always lists again.
  No progress tokens are sent, and progress notifications are dropped.
- On Windows there are no process groups, so a grandchild process may survive `close()`.
  The connection still ends when the server itself exits.
- Redaction finds only the secrets it was given. A server that echoes a secret in another
  form, such as base64, or a value shorter than the thresholds, is not caught.
- A tool timeout that runs out while a dead stdio server is still being restarted counts as
  a cut-off call, even though the `tools/call` was not sent yet. The run then pauses when it
  did not have to. That is the safe direction.
- `max_restarts` counts over the client's whole life, not per hour. A long-lived client whose
  server crashes now and then will eventually stop restarting it.

## Decision (owner)

> (open: to be written by the owner)

Questions for the owner:

1. Accept C, a dual-era client on asyncio and httpx, over wrapping the official SDK?
2. Should `readOnlyHint` also count only with `trusted=True`? That is stricter than the brief.
   Then every tool of an untrusted server is a side effect, with a `tool_started` record and
   a pause when it is cut off. **Default taken 2026-12-26, owner to confirm: yes, and
   `destructiveHint` too (T-1).** Every tool of an untrusted server now needs approval until
   a `ToolPolicy` marks it; safer, and noisier.
3. Keep the `_meta` key `meshloop/idempotency-key`, or use a reverse-DNS prefix? (And send
   no attempt number, as above?)

## Consequences

- `meshloop.mcp` is a subpackage. It is not imported by `import meshloop`, so programs that
  use no MCP pay nothing for it.
- Its errors (`MCPError` and four subclasses) are `MeshloopError`s, in the one error tree.
  The merge that brings in this module (slot M2) moves their definitions from
  `meshloop/mcp/_errors.py` to `meshloop/errors.py`, with every other error. Either way they
  are imported from `meshloop.mcp`, and the path `meshloop.mcp._errors` keeps giving the
  same classes. They are not exported from `meshloop` itself, because no core module raises
  them. A tool call that an agent makes never raises one: it becomes a result the model
  reads, or an unknown outcome the run pauses on.
- Tests: a stdlib-only test server (`tests/sdk/data/mcp_server.py`) runs both eras and the
  faults (crashes, silence, junk on stdout, floods on stderr, ignored signals, start
  failures). An `httpx.MockTransport` fake covers Streamable HTTP. The interop tests run the
  official SDK's server over stdio and over loopback HTTP, and they skip when `mcp` 2.x is
  not installed. Two more run a legacy-only MCP SDK 1.x server over HTTP when 1.x is
  installed instead, and check that every session it opened, the probe's included, is
  ended. The `interop` dependency group (`mcp` and `uvicorn`) keeps them running in CI: one
  test job installs that group, and one installs SDK 1.x for the legacy-only tests. `mcp`
  needs pydantic 2.12, so neither ever enters the lowest-pins job.
