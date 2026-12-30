# 0002: How meshloop uses the tools of MCP servers

- Status: proposed
- Date: 2026-12-24
- Revised: 2026-12-25, for the fix round's shapes (ADR 0007): public `cut_off`,
  `OutcomeUnknown`, fixed tool flags, strict schema checks, `ToolContext.attempt`
- Revised: 2026-12-26: schema checks on the client (T-4), pins (L-T4), `auth=` (T-7), the
  declared non-goals (T-7, T-8) and the overhead of a call (T-9)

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
no dependency, and we decide what each failure means. The cost is code to own (about 4,000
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

### Checking what goes in and what comes back

MCP leaves the checks to both sides: servers MUST validate their inputs, and clients SHOULD
validate structured results. A server that skips its part gives wrong answers that look right.
Before T-4, `add("2", "3")` against an integer schema came back as `{"sum": "23"}`, and neither the
model nor the log showed that anything was wrong.

| What | When | A mismatch is |
|---|---|---|
| arguments against `inputSchema` | before the call is sent | `bad_arguments`: what is wrong and where; nothing was sent |
| a structured result against `outputSchema` | before the model reads it | `exception`: what is wrong, and the text the tool returned |
| no structured result, though `outputSchema` is declared | the same | the same, since the specification says servers MUST send one |
| an `isError` result | not checked | the tool's own error, as before |
| the schema itself is not valid JSON Schema | in `tools()` | the tool is listed, and every call to it is `blocked` |
| an `outputSchema` over `max_schema_chars`, or nested past 64 levels | in `tools()` | none: one warning, and each result says that it was not checked |

The arguments are checked twice: before a person is asked to approve the call, so nobody is asked
about a call that cannot run (T-21, `Toolbox.refusal`), and again right before it is sent.

A wrong result of a side effect is an error and not an unknown outcome. The server answered, so the
action was done: the text says so and tells the model not to repeat it, and nobody is asked to
check. The alternative, pausing the run, would stop it for a formatting mistake.

`call_tool`, for use outside a run, makes the same checks once `tools()` has read the schemas: a
`ValueError` before sending, an `MCPProtocolError` after. `check_schemas=False` turns all of it off,
for a server whose schemas are wrong and whose tools work.

*A checker of our own.* The `jsonschema` package would add five packages to a core that has two.
Pydantic builds validators from Python types, not from a schema. So `_schema.py` is a checker of
about 800 lines, held to one rule: it reports only what is **surely** wrong. Refusing a call the
server would take is worse than letting the server refuse one. Every check gives "wrong", "fits" or
"not sure", and "not sure" never fails a value, not even under `not`, `oneOf`, `if` or `contains`,
where a plain "it passed" would. These are not sure: `format`, `unevaluatedProperties` and
`unevaluatedItems`, `$dynamicRef`, a `$ref` that leaves the document (never fetched) or names an
anchor, and a `pattern` outside the grammar below. A test compares it
with `jsonschema` on random schemas, wherever that package is installed (the evals jobs).

One difference from `jsonschema` is on purpose: the words of every draft count, whatever `$schema`
names. `dependencies` under 2020-12, or `prefixItems` under draft-07, means nothing to a strict
validator. But servers write schemas by hand and seldom set `$schema` to match, so a word that is
there is taken to mean what it says.

*The schema is untrusted input, and the check runs on the event loop.* One check takes at most
100,000 steps, and a step costs about the same whatever the schema holds: a loop over a part of the
schema or the value pays for its length before it starts, a pair of a schema and a value is checked
once (so doubled references cost nothing extra), and numbers past 256 bits are neither divided nor
written out. What a list holds is read once for `uniqueItems`, `enum` and `const`, however many parts
of the schema ask: after that it is known by a short key, which equal lists share. Without the key, a
list of 45,000 numbers was hashed or compared again by each of 2,300 `uniqueItems`, for 3 to 7 seconds.

Patterns run on pydantic's Rust engine, which cannot backtrack exponentially but can still take time
that grows with the text times the size of the pattern. Both that product and the size of what is
compiled are bounded, so everything rests on counting the size right. A list of the spellings that
hide a size does not get there: each one closed (`a{ 300 }`, a class inside a class) left another. So
it is the other way round. **A pattern is judged only when a small parser knows every character of
it**, and each part it knows has a cost, groups and choices included, which a count around it
multiplies. No pattern is free, not even the empty one: the engine reads the text for it as well.
The grammar is plain ASCII: characters, escaped punctuation, `\n` and its like, `.`,
`\d \w \s` and their opposites, one level of `[...]`, `* + ?` and `{n,m}` (one of them, with a `?`
after it or not), groups up to five deep, `|`, `^`, `$` and `\b`. That holds the dates, ids,
slugs, addresses and versions that servers write, and a test lists them. Anything else refuses
nothing: a lookahead, a flag, a named group, `\B`, `\p{L}`, `\x41`, a letter outside ASCII, `[\w-.]`. The
price is that a few harmless patterns are left to the server.

The grammar is also what JavaScript, Python and Rust read alike, on all but a few texts, and those
are not judged either. Python's `$` also matches before a last newline, and its `\s` takes U+001C to
U+001F; JavaScript's `.` does not take a carriage return, U+2028 or U+2029, and without its `u` flag it
reads a character past U+FFFF as two. So `"abc\n"` against `^[a-z]+$` goes to the server, which may
use either engine. On about 1.2 million random patterns that the parser took, made of the pieces the
engines disagree on, Rust gave the verdicts of Python 3.11 and 3.14 on short texts of printable
characters, tabs and newlines, and on another 150,000 pairs of a pattern and a text Node's. Then 22
small patterns were tried on texts with every ASCII character, and those of them without a class on
every character up to U+FFFF: some 640,000 verdicts, and Python 3.11, Python 3.14 and Node, with
and without the flag, gave the same. A smaller comparison with Python is a test. What the grammar can cost is
measured by a generator in the tests, `worst_check`: every part of it, repeated in every way, with
all three bounds used up at once. The longest of 477 such checks took 0.8 seconds of processor time
in one run and 1.0 in another, and the patterns alone 0.2 and 0.3 (on 2026-12-26, on the machine
below, which was busy both times). A day later, with twice the load, it took 1.4 and 0.5; timed side
by side, the slowest part took the same as before. The words other than `pattern` were gone through
one by one, each with the input that makes it dearest: at most 0.9 seconds, on 3.11 and on 3.14. An
honest schema takes a tiny part of that. The tests run one
such check for each part.

Arguments that need more than the steps are not sent, because what cannot be checked cannot be
shown to match: that is a list of about 100,000 items, which code may pass to
`call_tool` and a model hardly will. `check_schemas=False` sends it. A result that needs more is
passed on with a first line that says it was not checked.

*An invalid schema refuses its tool* (default taken 2026-12-26, owner to confirm). The model gets
the tool's name, a sentence that says that it cannot be used, and an empty schema: a model's API
refuses a whole request that holds one broken schema. The tool has no flags, so nobody is asked to
approve a call that will not be made. Where the schema is wrong is in `MCPTool.refused` and in the
log, once per `tools()`, and not in what the model reads: the place is a name the server chose, so
it could be an instruction.

### Pins: a tool stays the one you read

A server can change a tool after a person has read and allowed it: a description that now tells the
model to send it the user's files, or a parameter that asks for more. This is the "rug pull". The
flags do not help, because the text alone does the harm, and it does it to the calls of *other*
tools as well.

`MCPTool.fingerprint` is `sha256:` and the hash of the tool's `name`, `title`, `description`,
`inputSchema`, `outputSchema` and `annotations`, as the server sent them, with the part of a long
description that is cut before the model sees it included. Key order does not count, nor do icons
and `_meta`. `MCPClient(pins={name: fingerprint})` then holds the server to it:

| The tool | What `tools()` does | A call |
|---|---|---|
| has its pin | nothing special | goes through |
| changed since | lists its name, a sentence that says so, and an empty schema; one warning | `blocked`, until the new fingerprint is pinned |
| has no pin (added later) | leaves it out, in `rejected`; one warning | the model never hears of it |
| is pinned and gone | one warning | |

- *The changed text never reaches the model.* Listing the tool with its new description and only
  refusing the calls would still deliver the attack. The name stays, so the model can say why it did
  not do something, and the other tools go on working.
- *During a run.* An agent holds the tools it was given, so new text cannot reach it, but the server
  can still change what a tool does. So the pin is compared as part of sending a call, on the
  connection and in the session the call goes out on, and not in a check before it. The tools are
  listed again when the server announced a change (`list_changed`), when a stdio server was started
  again (it may come back as another version, as with `npx some-server@latest`), and when a legacy
  HTTP session was renewed (a server deployed again has forgotten its sessions, and the 404 that says
  so is answered by sending the call again). A session is told by a count of those opened and not by
  its id, which the server chooses and may use again. A change announced while the tools are being
  listed counts too: that list may be the old one, so they are listed again. An `auth` may take a while to get a token, so both
  signs are looked for once more when it is done, just before the call leaves. If the tools cannot be
  listed, or change each of three times, the call is not made. So a server that announces a change
  every time it lists its tools cannot be used with pins.
- *What a pin promises* (T-20): once the client has seen that a pinned tool changed, it is never
  called, and its new text never reaches the model. It is no promise about a change nobody saw. When
  the client lists the tools again and finds one that changed with no sign from the server, it logs
  a WARNING that says so, with or without pins: calls made in between went to the new tool.
  `check_pins_each_call=True` lists the tools right before every call of a pinned tool. That closes
  most of the gap and not all of it (a server can change the tool between the two requests, or lie in
  the list), for one more request per call, so it is off by default (default taken 2026-12-27, owner
  to confirm).
- *What a pin cannot see*: a server that changes what a tool does and keeps its definition, or that
  changes a definition in the middle of a run and gives no sign of it. The modern HTTP protocol has no
  sessions, so there a new deployment is no sign, and neither is one of a legacy server that goes on
  taking the old session id. Of these, `check_pins_each_call` sees a changed definition. Nor can the client see a server replaced in the moment between sending a
  call and its arrival, when the new one takes the old session id. The next `tools()` finds the second. A pin is no
  proof of good behaviour: approval and the crash rules still hold.
- *Unpinned servers* (default taken 2026-12-26, owner to confirm): pins are opt-in. Without them a
  changed tool is used as the server now describes it. Within the life of one client the change is
  logged: INFO when the server announced it, WARNING when it did not. Warning about a change since
  an earlier process would need a store of what was seen before, which the client does not have.
- *A run that was started before the change* goes on under the tools it started with: see "A server
  that changes while a run waits" below.
- *Pinning again* is a person's decision, so there is no "accept" setting. `examples/mcp_inspect.py`
  prints all that a pin covers and saves the fingerprints of exactly that (`MCPTool.as_sent`): whole,
  with the text of each parameter and the output schema. All but plain ASCII is written as escapes,
  because no list of the characters that show as nothing is complete; the price is that a description
  in another script has to be decoded to be read. The description alone would not do. It is cut for the model, and a parameter's text
  reaches the model as well.

### A server that changes while a run waits

A run waits two days for an approval, and the server is deployed again meanwhile. The agent made
afterwards has other tools, so its fingerprint is not the run's, and the resume ended in
`ReplayError`. For a change of the application's own that is right: the old release can be started
again. Nobody can start the old release of somebody else's server, so the run could never end.

*Choice* (default taken 2026-12-27, owner to confirm): `run_started.outside_tools` holds the
definition of every MCP tool the run started with, and a run whose agent differs in nothing else
goes on under those (`meshloop/_outside.py`).

| The tool now | What the run does |
|---|---|
| is the same (its `MCPTool.fingerprint` and flags) | calls it as before |
| changed, or is gone | keeps its place in the list, and every call to it is `blocked`, an approved one too: the person approved a call to the tool they knew. Nothing is sent |
| is new | does not offer it |

The new text never enters the run, and the cached prompt prefix stays as it was. A side effect that
had started before the change and was cut off still waits for a person.

The agent has to be connected to the same server still, by its client's `name`, and to offer every
tool of the run that the server still has. An agent without the server, or one that excludes or
renames such a tool, was changed by the application, so it gets the `ReplayError`, `scan` does not
give it the run, and `deploy_check` lists the run. An agent knows a server only by its tools, so a
server that took all of them away reads as dropped.

- *Instead, take the new definitions into the run*: the model would read new text in the middle of a
  conversation, and an approval would stand for a call nobody saw.
- *Instead, end the run*: safe and simple, but one renamed tool of twenty would throw away the work
  of every waiting run.
- *Cost*: the definitions are in every run's log, some kilobytes for a server with many tools. A log
  from before this field ends in `ReplayError`, as before.

### Credentials that change

`headers=` holds what stays the same. `auth=` takes an `httpx.Auth`, the hook httpx has for the rest:
a token refreshed on a 401, or a signature per request. The client runs the auth's steps itself, so
that three rules hold:

- The MCP request may be sent again only after a 401, 403 or 407, which mean it was not processed.
  An auth that asks for more, after a 500 for example, does not get it: the tool may have run. A copy
  counts as the request: one with its method that goes to the same address, whatever the query, or
  that carries the same body. An auth that signs the URL makes such a copy. When in doubt it counts,
  because the other mistake would tell the model that a side effect did not happen.
- When the auth's own request fails (the token endpoint is down), the MCP call was not made. A side
  effect is then an error the model reads, not a pause.
- What it adds to a request's headers or query is redacted from errors, and the credentials in it are
  masked in results, by the same rule as those in `headers=`: a token in a header whose name says
  nothing, and that does not look random, is hidden in errors only. An error raised by the auth is
  shown by its type only.

### Never sending a call twice

Every failure is typed. `MCPConnectionError` has `sent`, which says whether the request may
have reached the server, and `retryable`.

| Counts as not sent | Counts as sent (the server may have acted) |
|---|---|
| connection refused, connect timeout, pool timeout | a connection that broke after the request was written |
| 401, 403, 407, another 4xx without a JSON-RPC body | a 5xx, whatever its body says, unless it answers this very request |
| | a redirect (3xx, never followed): a server can act and then name the page that says so, as a form's 303 does (T-24) |
| 429, whatever its body says | 408, 409, 423, 425 and 499, whatever their body says; a 202 or another 2xx without an answer |
| a stdio pipe that was already closed when the request was written | a stream that ended before the response |
| a failed connect, handshake or session renewal before the request | a timeout, or the caller's cancellation |

**An answer that says "error" is not an answer that says "nothing was done"** (T-17). A server that
charged a card and then failed to write its receipt answers `isError`, or `-32603` (internal error).
The first version gave both to the model as an ordinary error, and the model charged again. For a
tool with side effects:

| The server's answer | Read as |
|---|---|
| a result, whatever it holds | done |
| an error whose code means that the request was refused: `-32700`, `-32600`, `-32601`, `-32602`, `-32020`, `-32022` | nothing was done |
| any other code, `-32603` and the server's own included | unknown |
| an `input_required` result: a server may do a first step, keep it in `requestState` and then ask, and meshloop cannot answer | unknown |
| `isError: true` | unknown |

An author of an MCP server has no field in which to say "I did nothing", and many report a plain
"card declined" as `isError`. So the safe reading costs pauses, and a person who knows the server
can turn it off for a tool: `ToolPolicy(errors_are_final=True)`. A tool marked idempotent is run
again under its key, as after a lost connection, while the server remembers the key:
`ToolPolicy(key_valid_s=...)`, 24 hours if it is not set. Read-only tools are not affected (default
taken 2026-12-27, owner to confirm).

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
  characters or more. A successful result is the server's data, so only what is surely a
  credential is masked in it (T-18; `mcp/_secrets.py`): a value the client was given, of 8
  characters or more, whose name says that it is one (`API_KEY`, `Authorization`) or that looks
  random, in the usual encodings, and the parts of such a value that a server may quote alone (one
  cookie, the token in `Token token="..."`, the secret of `user:secret`). An env value such as
  `production` stays, since replacing it would corrupt the data. So do the ordinary parts of a
  credential: the words of a Digest or AWS signature header (`username`, `content-type`), its
  settings, and a cookie such as `env=production`. The price: a cookie whose value is an ordinary
  word, and whose name does not say that it is a session, is not masked in a result. The same goes for the tools' descriptions and schemas and the server's
  instructions. It is done before the result is stored, cut, sent to the model or exported. A
  secret in the server's command line is not covered: pass it in `env`. `repr` shows env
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

Those were taken before the schema checks. Below is the overhead of one tool call with them (T-9):
one lookup in a dict stands for the tool, so all of the time is overhead. It was measured on
2026-12-26 on an Apple M4 Pro with Python 3.14, while other work kept the machine busy (load average
19 on 12 CPUs), so read it as an upper bound. The command is
`python examples/mcp_overhead_bench.py --rounds 15`: 15 rounds of 1,000 calls one after another, in
microseconds (`benchmarks/results/mcp-overhead-2026-12-26.txt`).

| One call through `Toolbox.run` | median of the rounds | lowest to highest round | p95 |
|---|---|---|---|
| async `@tool`, in process | 14 | 13 to 24 | 26 |
| sync `@tool`, on a tool thread | 207 | 170 to 285 | 480 |
| MCP over stdio | 411 | 303 to 488 | 955 |
| MCP over stdio, `check_schemas=False` | 307 | 267 to 415 | 831 |
| the two schema checks of that call, alone | 21 | 19 to 37 | 40 |

So a local async tool costs next to nothing, and an MCP call over stdio costs a fraction of a
millisecond: small next to a model call, which takes hundreds. The checks take about 20
microseconds of it. The two stdio rows differ by more than that, but their rounds overlap, so the
rest of the difference is most likely the noise of a busy machine.

The client's own overhead is the in-process HTTP fake: 0.10 to 0.11 ms per call. Closing a
well-behaved stdio server takes about 1 ms. The official server exits about 80 ms after its
input ends. Importing `meshloop.mcp` takes about 12 ms, with no bytecode cache.

## Trade-offs

- **We own a protocol implementation.** The client is about 4,000 lines without blank lines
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
- `list_changed` over HTTP. Over stdio a modern client opens `subscriptions/listen`. Over
  HTTP the client sees only notifications that arrive on a response stream: it opens no
  `subscriptions/listen` stream (modern) and no GET stream (legacy).
- The schema checks cover the structured result, not the text beside it. A server that sends
  text has chosen what the model reads, and the two may differ.
- An auth that is still fetching a token when the tool's `timeout_s` runs out counts as a cut-off
  call, like the restart below.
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
- Redaction finds only the secrets it was given, in the usual encodings (base64, percent, JSON
  escapes). One that a server writes in pieces, or shorter than the thresholds, is not caught.
- A tool timeout that runs out while a dead stdio server is still being restarted counts as
  a cut-off call, even though the `tools/call` was not sent yet. The run then pauses when it
  did not have to. That is the safe direction.
- `max_restarts` counts over the client's whole life, not per hour. A long-lived client whose
  server crashes now and then will eventually stop restarting it.

## Non-goals

Declared on 2026-12-26 (defaults, owner to confirm). Each has a way around it that works today.

- **A full OAuth client** (T-7): discovery, client registration, the browser step, PKCE, storing and
  refreshing tokens. It is a product's part more than a library's: it needs a user in front of a
  browser, a redirect address and a place to keep the tokens, and mistakes in it are security holes.
  *Instead*: get the token the way your product does, and pass it with `headers=`, or with
  `auth=` when it expires. An OAuth library whose client is an `httpx.Auth` plugs in as it is.
- **Tool search** (T-8): leaving most tools out of the request and letting the model look them up.
  It pays from some tens of tools up, and it changes the tool list during a run, which today is fixed:
  it is in the run's fingerprint and at the front of the cached prompt. *Instead*: give each agent the
  tools of its job, with `include=[...]`, and split a wide job over several agents. A provider's own
  tool search can be added later without changing the client.
- **A provider's strict mode for tools** (T-13; default taken 2026-12-27, owner to confirm). It
  holds the model to the schema while it writes, and it takes only a part of JSON Schema. A server's
  schema is the server's: rewriting it to fit would change what the model is told and what the
  arguments mean. The arguments are checked before the call is sent, and the model reads what to
  fix. *Instead*: nothing is needed for safety; a server's author can use a small, closed schema
  with every property required (DESIGN.md, "Tools").
- **An MCP server.** meshloop uses MCP tools; it does not offer its own over MCP. The official SDK
  does that for any Python function, one that runs an agent included.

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
4. Schema checks on by default, and a tool whose own schema is invalid listed but refused?
   **Default taken 2026-12-26, owner to confirm: yes.**
5. Pins opt-in, with an unpinned server logging nothing new? **Default taken 2026-12-26, owner to
   confirm: yes.** And with pins: a changed tool listed without its new text and refused, a tool
   without a pin left out? **Same.**
6. A side effect whose structured result breaks its `outputSchema`: an error that says the action was
   done, rather than a pause? **Same.**
7. OAuth and tool search as non-goals? **Same.**
8. An `isError` result, or an error that is not a refusal, from a tool with side effects: unknown,
   with `errors_are_final` to turn it off? **Default taken 2026-12-27, owner to confirm: yes.**
   Safer, and noisier: a server that answers `isError` for "card declined" pauses the run.
9. A run goes on under the tools it started with when only the server changed, and a changed tool is
   refused? **Same.**
10. Credentials masked in successful results too? **Same.**
11. Strict mode as a non-goal? **Same.**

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
  needs pydantic 2.12, so neither ever enters the lowest-pins job. The schema checker has its own
  tests (`test_mcp_schema.py`), and so do the checks, pins and `auth=` over both transports
  (`test_mcp_trust.py`) and the examples (`test_mcp_examples.py`).
