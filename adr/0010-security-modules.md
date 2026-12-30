# 0010: Security modules: egress, redaction, secrets, the taint gate and the sandbox

- Status: proposed
- Date: 2026-12-25

## Context

A tool that fetches a URL the model chose can be steered anywhere: to the cloud metadata
service at 169.254.169.254, to a database on the private network, or to a server that
collects whatever the agent sends it (OWASP ASI02, LLM02, LLM05). At `dcddf4f` meshloop has
no egress control. The old platform's filter (`app/agentmesh/tool_registry/egress.py`) had
two bypasses: a URL-prefix rule matched `https://api.supplier.com.attacker.test/x` and
`https://api.supplier.com@attacker.test/x`, and only `request()` was checked, so `stream()`
went around it. meshloop also has no threat model: nothing says which threats it defends,
which it leaves to the product, and which tests prove the defences.

This record covers the security modules. Its first part, written with L-S2 (merge M29), is
the egress guard (`meshloop.net`) and the threat model (`THREAT_MODEL.md`, the L-S1 draft).
Sections H to L, written on 2026-12-26, add redaction and the secret registry (L-S4), the module
halves of the taint gate (L-C14) and of marking (L-C15), and the sandbox (L-S3). ADR 0009 owns every name, field, event and the
decision order; no part of this record adds one: no event, no field, and no name in
`meshloop.__all__`.

Each section gives the problem, the choice, the other options, why, and the cost.

## A. Where the guard sits

**Problem.** A check in `request()` misses `stream()`, `send()`, each redirect hop, the
requests an auth flow makes, and URLs that `base_url` or an event hook changes.

**Choice.** Two checks, both inside the client `guarded_client` returns:
- The client's transport checks each request: every request httpx sends passes through
  `handle_request` (or `handle_async_request`) after hooks, auth, `base_url` and redirects
  have shaped it, and before any byte is sent.
- The pool's network backend checks each new connection: the host and port again, then
  every address the name resolves to, and it connects to an address it checked.

**Other options.**
- A subclass of `httpx.Client` that overrides `request` and `send`: the old filter's bypass,
  one level down.
- Event hooks: they see the request but not the addresses, and the caller can remove them.
- A proxy outside the process that enforces the list (such as Smokescreen): the strongest,
  because it covers code that builds its own client too. It is a deployment piece, not a
  library, and it is what code from strangers needs (with the sandbox, L-S3).

**Why.** The transport is the one place every send passes; the backend is the one place that
sees the address a connection goes to.

**Cost.** The connection check uses httpx and httpcore internals that are not public API
(`transport._pool`, `pool._network_backend`; it also reads httpcore's public
`pool.connections`). `guarded_client` checks their types and refuses a transport whose
internals moved (a `ConfigError`), so an httpx release that changes them fails closed when
the client is made, and a test shows it. CI runs the tests on the lowest httpx allowed
(0.27.0) and on the newest (0.29.0 today). A transport of the product's own (`transport=`)
gets the request checks only.

## B. What a policy allows

**Choice.** Nothing, unless an entry allows it:
- `"api.example.com"`: that host exactly, in the lower case and IDNA encoding httpx sends,
  one final dot removed, on the scheme's own port; `"api.example.com:8443"`: that port only.
- `"*.example.org"`: every subdomain, at any depth, never `example.org` itself; a wildcard
  needs two labels or more (`*.com` is refused).
- An IP address only when it is listed, IPv4 in dotted decimal, IPv6 in brackets.
- `https` only, unless the policy lists `http` too. A user name or password before the host
  is refused.
- Exactly one Host header, naming the host and port the request goes to. Request extensions
  other than `timeout` are refused: `target` sends another request line (an absolute-form
  URL, a CONNECT), `sni_hostname` names another host to TLS, and an unknown one may change
  what a later httpcore sends. `trace` is refused too: httpcore calls it with the live
  request and connection options, so a callback can change the Host header, the request
  line and the TLS name after the check (the connection's address stays checked, in the
  backend).
- The guard checks and sends its own copy of each request: a new request object with its
  own headers and its own extensions dict. httpcore keeps the extensions dict it is given
  and reads `trace` from it at each step of sending, so without the copy, code that still
  holds the caller's request (another task while this one waits for its connection, another
  thread) could add a `trace` callback after the check, and it would rewrite the request
  line and the Host header on the wire. The URL cannot change, and the body stream is
  shared: it decides what is sent, not where.
- An entry that cannot be read exactly is a `ConfigError`: a URL, a path, an IPv6 zone, a
  numeric host that is not dotted decimal (to the operating system `2130706433`,
  `0x7f000001` and `127.1` all mean 127.0.0.1), an IP with a final dot (a resolver looks it
  up as a name), a port outside 1-65535.

**Other options.** URL-prefix rules (the old bypass); regular expressions (easy to get
wrong); a suffix match without the dot, which lets `evilsupplier.com` through.

**Why.** Each rule closes a bypass in the catalogue of `tests/sdk/test_net.py`, and a
mutation run showed each test fails when its rule is turned off.

**Cost.** One entry per host. A Unicode host and its punycode are the same entry. A guarded
client takes no `trace` callback: a product that wants to watch its requests uses event
hooks, which run before the check, or wraps the client. The copy costs one header list
and one small dict per request. A transport of the product's own gets the copy, not the
request the client built (`response.request` is still the client's).

## C. Addresses and DNS

**Problem.** A name that is allowed can resolve to a private address, and a name can answer
differently on a second lookup (DNS rebinding). The security plan accepted that window as a
limit.

**Choice.** For each new connection the name is looked up once, and every answer must be
public: not loopback, private, link-local (169.254.169.254), carrier-grade NAT, reserved,
documentation or multicast. An IPv4 address carried in IPv6 (mapped, NAT64, 6to4) is
judged as itself. An IPv4-compatible address (`::a.b.c.d`, deprecated by RFC 4291) is never
public, whatever it carries: it lies outside 2000::/3, and no working network hands one
out. One answer that is not public refuses the name, unless
`allow_private=True` or the policy lists that address. The connection then goes to a checked
address, so a changed answer cannot move it. A listed address is connected to without a
lookup. Each checked address is tried in turn when one refuses the connection or does not
answer in time. A unix socket is never connected to. TLS still checks the certificate
against the name: httpcore passes the URL's host as `server_hostname`.

The async client looks a name up the way httpcore does, through anyio: within the connect
timeout, and a cancel stops the wait at once. A resolver given to the policy (tests give
one) runs on a worker thread. The sync client looks it up inline, as
`socket.create_connection` does.

**Other options.**
- Let httpcore look the name up and check the peer address after the connect: the TCP
  handshake has already reached the internal host by then, which tells an attacker which
  internal ports are open.
- Check the answers, then let httpcore look the name up again: the rebinding window stays.

**Why.** Checking and connecting from one lookup closes the rebinding window.

**Cost.** Happy Eyeballs is lost: the addresses are tried one after another, each within
the connect timeout, where httpcore's own async backend races them. A host whose first
address drops packets takes one connect timeout longer.

## D. Proxies, mounts and transports

**Choice.** Proxies are never used. `trust_env` is forced off, so `HTTP_PROXY` and the rest
are ignored; `trust_env=True`, `proxy=`, `proxies=`, `mounts=` and `app=` are refused, and so
is a transport that sends through a proxy. A transport given to `guarded_client` is taken
over: each connection its pool makes is checked, even for a plain client that shares it. A
transport that has already made a connection, or already serves a guarded client, is
refused.

**Why.** A proxy makes the connections itself, so the address check would see only the
proxy. A mount or an app answers requests the guard never sees.

**Cost.** A product whose network allows egress only through a proxy cannot use
`guarded_client` yet (open item 5).

## E. The error

**Problem.** The security plan (S5) made `EgressDenied` a `ToolFailure` of the kind
`"blocked"`, so the model would read `Error (blocked): ...`. Two rules stand against it.
ADR 0007 J takes a `ToolFailure` at its word: raised while a tool handles the timeout of a
side-effecting request, it would tell the model the action failed when it may have
happened, and the model would try again (a second payment, TOOLS-1). And every error class
belongs in `errors.py`, which cannot import `tools.py`, where `ToolFailure` lives.

**Choice.** `EgressDenied(MeshloopError)`, with `reason` (`"scheme"`, `"userinfo"`,
`"host"`, `"port"`, `"address"`, `"header"`, `"extension"` or `"socket"`) and `url`
(`scheme://host:port` only, never the path or the query, which can hold secrets). It moves
to `errors.py` when L-S2 merges, and `meshloop.net.EgressDenied` stays the same class. It
joins `meshloop.__all__` only if a core module raises it, and none does. A tool that lets
it out gives the model `Error (exception): EgressDenied: https://169.254.169.254:443 is not
allowed: the address is not on the allow list`. It is no `httpx.HTTPError`, so a tool's
`except httpx.HTTPError` neither retries it nor reports it as a network failure.

**Other options.**
- A `ToolFailure` of the kind `"blocked"` (the plan): the double payment above, and it could
  not live in `errors.py`.
- A subclass of an httpx error: tools that catch `httpx.HTTPError` would swallow it, and as
  a `NetworkError` the runner would read it as "the request may have left".
- `PermissionError` or `ValueError`: `except MeshloopError` would miss it.

**Why.** A refusal is the guard's, not the tool's verdict on its own action, so the runner
should still judge what happened before it.

**Cost.** The model reads the kind `exception`, not `blocked`; the message says what was
refused. A tool that wants `blocked` catches the error and raises
`NothingDone(str(exc), kind="blocked")` itself, when none of its requests was sent.

## F. Names

**Choice.** `EgressPolicy`, `guarded_client`, `guarded_transport` and `EgressDenied` live in
`meshloop.net`, and `import meshloop` does not import it. `guarded_transport(policy)` (2026-12-27) is
the async client's transport on its own, for a library that makes its own `httpx.AsyncClient` and
takes a transport: `StreamableHTTP(url, transport=guarded_transport(policy))`. What the client does
around the transport stays the library's: whether it follows redirects, for one. Each hop still
passes through the transport, so each is checked. `meshloop.__all__` does not change.

**Why.** A feature module keeps its names in its submodule, so the top-level API stays the
core.

## G. The threat model page

**Choice.** `THREAT_MODEL.md` at the root has one row for each of LLM01:2025 to LLM10:2025
and ASI01 to ASI10: the threat in one line, meshloop's defence today with the code that does
it (`path:line`), the tests that prove it (pytest node ids), the status (`defended`,
`partial`, `planned in <package>`, or `accepted risk` with the reason), and what the product
must do itself. No row claims a defence that is not built and tested.
`tests/sdk/test_threat_model.py` checks, offline and in milliseconds, that every id has one
row, that every named test is one CI collects and runs, that every code reference names a
line of an existing file, and that every status is defined and names its package. It reads
the test files as source (ast) and imports nothing. A named test must be in a `test_*.py`
file under `tests/sdk` or `tests/conformance` (the folders CI runs), at the top of the file
or in a `Test*` class without `__init__`, the last binding of its name, with no `__test__ =
False` above it, and not marked to skip or to fail by itself, its class or its file (marks
reached through `import pytest as ...`, `from pytest import mark` or a module-level alias,
`pytestmark` assigned, annotated or added to, and `skipif(True)` included), and it must not
call `pytest.skip` or `pytest.xfail` as a top-level statement. An id names a whole test,
never one case: the case ids of a parametrized test cannot be read from the source. Its
self-tests feed each rule a page, a row or a test file with one fault and assert the exact
problem, so a check that can no longer fail is caught; the same test files run under real
pytest give the same verdicts.

**Cost.** Lines are those of `dcddf4f` (and of `net.py` in this draft), and other changes
move them; the test catches only a file that is gone and a line past a file's end. Reading
source cannot follow every way to skip a test (a mark applied by a helper function, a
`collect_ignore` in a conftest): the rules cover the forms Python and pytest give directly. A change
that renames a cited test or moves a cited file fails the test, and updates the row. The
final version (M61) points every line at its own commit and checks the ASI names against
the official OWASP text.

## H. What is redacted, and where

**Problem.** Error text was searched for two things: a user and password before a URL's host, and
query values. Many secrets stand elsewhere. A Telegram bot's token and a Slack webhook's key are in
the URL's path, a sign-in token is in its fragment, and a `Bearer` header or a database password
with a `/` in it is in no place the old rule looked. A verifier's error was not redacted at all, and
its traceback went to the log at WARNING.

**Choice.** `meshloop._redact` holds every rule, and meshloop's helpers call it on each error a tool
or a verifier raises, before the text is cut, stored, sent or logged. Two kinds of rule:
- *Known values*, registered by the app (section I), are masked wherever they stand.
- *Shapes*: in a URL, the user and password, every query value, the fragment, and each path segment
  that looks generated or follows a word such as `webhook`; `Authorization` and `Cookie` headers;
  `Bearer` and `Basic` values; `password=` and names like it; private keys; and tokens whose prefix
  names their vendor. The prefixes of some thirty more vendors were added on 2026-12-27, each only where
the vendor's own format has a fixed prefix and a length, and `api key provided: <value>`, the words
several of them answer with. Over 22,005 files of ordinary code and prose (200 million characters)
the new rules hit nothing but this repository's own test fixtures. A key without a prefix of its own
is still found only after a name, or when it is registered.

Shapes are only for errors, for what a verifier says, and for log lines, never for the output of a
tool that succeeded: a shape can be wrong, and that output is data the model needs exactly. A
verifier's `happened` text becomes the call's output, so it follows the same rule.

**Other options.**
- Only registered values: exact, but it protects nothing the app forgot to register.
- Shapes on every output as well: an order id or a commit hash in a page would become `***`.
- An entropy score over all text: many false hits, and still no rule a reader can check.

**Why.** Text hidden wrongly costs the model a detail. Text shown wrongly costs a key.

**Cost.** A UUID or a long hash in the path of a URL in an error is masked, although it may be only
an order's id. When an `@` follows, the digits after a colon in a URL count as the start of a
password, not as a port, unless the URL is a web address, a repository (`git+https`) or an image
(`docker`, `oci`). Shapes are a net with holes: a password in the middle
of a sentence has none. THREAT_MODEL.md lists the known ones.

These rules run on the event loop, over text a server may have written: a redirect's target is
quoted in the client's error. So each takes time in proportion to the text, and a test holds each
rule to it, on plain text and inside one long URL. An error's first 64 KB are searched, which takes
0.1 to 0.2 s at worst on a laptop; a `ToolFailure`, which the tool's own code wrote, up to its first
million characters, or up to the tool's `max_output_chars` if that is more. (Earlier versions had two slow patterns: 6,000 characters of `a:a:a:` in a URL
held the loop for 37 s, and 20,000 dots after `token=` for 6 s.)

What follows the searched part is dropped, and so is the last word before it, up to 4,096 characters
of it; the text then says that it was cut. The limit can fall inside a secret, and neither half of
one has to look like a secret. Ending the search at a space and searching the rest on its own was
tried and refused: it shows the key of an `Authorization: Bearer <key>` cut after `Bearer`, and the
later lines of a private key. A password that was taken for a port (`nonnumeric port: 'it's my pass`)
can hold spaces and its own quote, so on the line where the search ends it is hidden up to the limit,
with anything after it on that line.

A quoted path (`'/repo/hooks/x.py'`) is not read as a URL's, since it is far more often a file's. Only
Telegram's, Slack's and Discord's keys are found there, and the values of `?name=` and `&name=`.
`password=None` and an empty value stay: they are the cause of the failure, not a secret.

## I. The secret registry

**Problem.** Only the app knows what its secrets are. Without being told, meshloop can guess at
shapes in errors, and can do nothing about a tool that succeeds and returns a key.

**Choice.** `meshloop.secrets.SecretRegistry`: `add(name, value)` once, `get(name)` in a tool, and
`reveal()` where the value is sent. A `Secret` prints as `***` and cannot be pickled. From `add` on,
the value is masked in the whole process, in the forms it is likely to be written in (as it is,
JSON-escaped, percent-encoded, HTML-escaped, hexadecimal, base64): in every tool's result
and error, in a model provider's error, in what a verifier says and in every line meshloop logs; in
other libraries' log lines, with `SecretLogFilter` on a handler. (`RedactSecrets()` in `hooks=` is for
a toolbox of the app's own, whose results meshloop does not make.)
A value under 8 characters is refused, since masking it would blank ordinary words.

**Other options.**
- A registry per agent: safer against one tenant's value hiding text in another's run, but a log
  line belongs to no agent, and a value that is masked for one agent and shown by another is a leak.
- Masking inside the journal: it would catch every event, but the model would by then have read the
  value, and a log that differs from what was sent cannot be replayed.
- Masking the system prompt, the input and arguments as well: the request would no longer be what
  the caller wrote, and a tool would get `***` for an argument.

**Why.** Both texts and logs are written by the whole process, so what is secret is a fact about the
process. The place to mask is where a text enters the run, before it is stored and sent: the log,
the next request, a trace and an export are all made from it.

**Cost.** Masking stops accidents, not a tool that means to leak: a value split in two, reversed,
encrypted or encoded twice passes. The app must register before the first run. The result of a tool
that succeeded depends on a hook until the runner itself does it (open item 8).

## J. The taint gate

**Problem.** Text from outside can carry an order, and the model may follow it. No detector tells
such text apart reliably, so the damage must be stopped where it happens: at the call.

**Choice.** `meshloop.guard.TaintGate` asks where an argument came from. When a call to a sink (a
tool with `side_effect`, or one named in `sinks=`) carries a value that stands in outside text and
in no trusted text, a person decides. Outside text is every tool result except those of the tools in
`trusted=`, errors included, and the facts `meshloop.memory` puts in the input. Added 2026-12-27
(SEC-18; default taken, owner to confirm): each part of the input the caller marked with
`guard.Outside`, and the task another agent wrote after it had read outside text (source
`"parent"`; DESIGN.md, "Agents that call agents").
- A trusted tool vouches only for what it did not get from the run. A page can order "look up
  eve@evil.example", and the tool answers "0 customers match eve@evil.example". So once the model
  has passed a value it read outside to any tool, trusted results of that turn and later ones do not
  vouch for it, also when it was passed in parts. A trusted tool's error vouches for nothing, and is
  no outside text either.
- `mode="value"` compares arguments: a whole argument of 4 characters or more; a number, or a value
  of an enum or a pattern, at any length; and, inside a longer text, each address, host name and
  long number, and each whole line or sentence. Case, spacing, look-alike and invisible characters,
  and HTML and percent encoding make no difference.
- `mode="run"` asks about every call to a sink once the run has read outside text.
- Two more questions in value mode, after outside text (2026-12-27). A destination that no trusted
  text spells out was worked out by the model, so it asks. A destination is an email address, a URL's
  host, an IP address, a host with a port, an IBAN (its check digits must fit), a number of 9 digits
  or more that is no date, or a wallet address. A host alone ("evil.example") counts only in an
  argument whose name says it takes one (`url`, `host`, `domain`), since elsewhere it reads as a file.
  "Spells out" means in one place and in order, with "at" and "dot" read as signs. The first version
  asked only that each word stood somewhere in trusted text, and then a page could choose
  `bob@the-report.com` for a user who wrote "Send bob@example.com the report".
- The second question: a call to a side effect with nothing to check. No arguments, or only values
  the comparison cannot look at: true, false, null, 0, 1, a word such as "yes", a blank, or a text
  shorter than `min_chars` that is no choice of an enum.
- What an MCP server says of its tools is outside text from the first turn on, unless its client is
  `trusted=True` or the gate has `trusted_sources=["descriptions"]` (2026-12-27). An ordinary
  description lists the words of honest calls ("state is open or closed"). So an argument that is one
  plain word, a choice of its own tool's enum or a short number is not taken for a copy of a
  description, and of a schema only the texts with an address, a host, a code, a long number or a
  sentence are looked at. What a server hides in characters that do not show counts in full.
- With such a server a call with nothing to check asks from the first turn, also when nothing else was
  read. A description can order `close_account()`, and few tools take no argument. Reading and pinning
  the descriptions (`trusted_sources=["descriptions"]`) ends it.
- Unicode tag characters, which no screen shows and a model reads, are decoded before the comparison,
  and shown as their codes in a reason. `visible(text)` does the same for a call's arguments.
- `always_ask=` names arguments that need a person after any outside text, whatever their value, also
  when the call leaves them out: with no amount, a refund can mean all of it (SEC-27, 2026-12-29).
  A missing bcc means none, and the gate cannot tell the two apart, so it asks about both, and
  `always_ask={"send": ["bcc"]}` pauses every mail without one. That is the safe side, and no setting
  was added for it: the README says what to write instead (default taken 2026-12-29, owner to
  confirm).

The gate is judged from the run's log and its own settings alone, so a resume decides the same. A
call is judged by the results of the turns before its own: the model had not read its own turn's
results when it wrote the call, and counting them would make the decision depend on which of them a
crash let through. The settings are part of the run's fingerprint. Without a gate nothing changes,
the fingerprint included.

`Agent(guard=TaintGate(...))` turns it on: the approval step of the decision order asks the gate, and the
request builder marks the messages. The log keeps each result as it was.

**Other options.**
- A classifier or a second model that looks for injections: it can be talked round by the same text,
  costs a call, and answers differently on a resume.
- Tracking taint through values in memory: it is lost in a crash, and the model's own rewriting
  breaks it anyway.
- Run mode as the default. It is the mode with a guarantee, so this was measured
  (`tests/injection/`): 79 attacks and 31 honest tasks, with a scripted model that always obeys, and
  a gate with `trusted=` and `sinks=` set as in the README.

  | | attacks stopped | honest tasks held up |
  |---|---|---|
  | value mode | 67 of 79 | 9 of 31 |
  | run mode | 77 of 79 | 27 of 31 |

  (On the first 66 attacks and 27 tasks, before the rules of 2026-12-27: 20 and 3 in value mode, 57
  and 20 in run mode.)

  Run mode asks about nearly every honest task that acts, and a person who is asked each time stops
  reading. So value mode stays the default, tools that pay, refund or delete are marked
  `requires_approval=True`, and the README says when to choose run mode.
- Turning the gate on for every agent. It would pause runs that never paused before, and it cannot
  know which tools return the product's own data. So it stays opt-in for an existing agent, the
  README's starting setup turns it on, and an agent that reads outside text and acts without asking
  logs one warning. The warning reads the tools' URL arguments and the MCP clients' trust: it is a
  hint, and it misses a tool that reads strangers' text by an id.
- Asking about every side effect, always: `requires_approval` does that today, and people stop
  reading what they approve.

**Why.** The question "does this value stand in a stranger's text" has an exact answer, the same
each time, and one that can be shown to the person who decides.

**Cost.** Value mode does not find a name or an amount the model worked out or rewrote (cents for
dollars, a translation), nor an action a page chose and trusted values fill in: run mode does, and
asks more. An honest address the model knows by itself (a public site it was not told of), or makes
by a rule the user gave ("first name at acme.example"), now asks too, after outside text. Nor does it
find a payee of one plain word that only an MCP description names. It errs towards asking: a
common enum word or a number that is also on the page asks too, and so does an address the model
looked up by the address itself, even when your database knows it: look it up by an id, or trust the
tool that gave it. A trusted tool that changes a value before it repeats it, or that gives back what
a stranger stored in it, still clears it.

A check reads the run's text again, on the event loop. On a laptop, with 100 results of 20,000
characters, it takes about 0.1 s for an argument of up to 7,000 characters, and 0.2 to 0.7 s for one
of 40,000 (twice that when the machine is busy). A run with long pages and long arguments can narrow the checked ones with `sinks=`.
Keeping the prepared texts between the calls of one run would save most of it (open item 9).

In run mode, a read-only tool that takes a URL is checked like a side effect, since the URL can carry
data to any address (SEC-21). It is known by an argument's name or format, at any depth, or by a URL
in the call; value mode only warns about it. `sinks={"fetch_page": []}` says that a
read-only tool has nothing to check: no warning, and no question. For a tool with `side_effect` it means
the same as before: no argument is compared, and `mode="run"` still asks.

An agent used as a tool (`as_tool`) is such a tool when it, or an agent below it, can call one with
no gate that asks (SEC-26, 2026-12-29; owner to confirm). Before, a page could have a researcher
without a gate look something up "at evil dot example": the task held no URL, so nobody was asked,
and nothing warned. A gate below counts when it is in run mode, has the tool in `always_ask=`, or
has each of the tool's URL arguments in `sinks=`: one that looks only at `method` lets every URL
pass. An empty list in `sinks=` counts too, since it says that somebody looked. One with
`trusted_sources=["parent"]` leaves the question to the gate above, so it does not count. An agent
that reaches no such tool is not asked about. One that does is asked about at each hand-over, also
when it then fetches nothing: only its own gate can tell. In both modes a warning names the agent
and the tool, because no gate above can see what that agent reads and then sends by itself. Giving
such an agent the caller's gate in silence was the other option. It would pause runs whose maker
never asked for a gate, and change the fingerprint of every open run of that agent.

## K. Marking outside text

**Choice.** `mark` puts a result from outside between `<tool_output ... trust="untrusted">` tags, and
`add_note` adds one sentence to the system prompt that says what they mean. A tag of ours inside the
text loses its `<`, also with spaces or invisible characters in it, so the text cannot end its own
mark. Marking changes only what is sent, never the log, and gives the same bytes each time, so the
prompt cache holds. The strings are fixed: a run in flight must send the same bytes when it resumes.

**Why, and what it is not.** A model that is told which text is data obeys it less often. That is a
lower chance, not a guarantee, so marking goes with the gate and never instead of it.

## L. The sandbox

**Problem.** Code a model wrote may have been written by a page it read. meshloop had no safe place
to run it, so a product would reach for a shell tool.

**Choice.** `meshloop.sandbox.DockerSandbox` runs each piece of code in a new container: no network,
a read-only root with a small `/tmp` where nothing can be executed, every capability dropped,
`no-new-privileges`, an unprivileged user, and limits on memory (no swap), processes, CPU and time.
Nothing is mounted and no variable is passed. The code goes in on standard input, never on the
command line. Output past a cap is read and dropped. The container is removed however the run ends:
the runner asks Docker again until the container is gone and its client is done, for up to 15 s, also
while the run is being cancelled. When Docker's daemon cannot be reached at all, the call fails at
once: most likely no container was made. The daemon can also go away between making the container and
starting it, and Docker's client then says the same, so a WARNING names the container and the command
that removes it. `sandbox_tool(sandbox)` is the tool. It is opt-in, `import
meshloop` never needs Docker, and the caller gives the image:

    DockerSandbox("python:3.13-slim@sha256:<digest>")

Pin it by digest, since a tag can point at another image tomorrow. meshloop never pulls it
(`--pull never`): pull it when you deploy. There is no option to mount a folder
or to open the network.

**Other options.**
- A subprocess with resource limits: it keeps the host's files and network.
- Restricted Python in the same process: one language feature left open is enough to escape it.
- A micro-VM or a hosted sandbox: stronger, and a service to run or to pay for. `runtime="runsc"`
  (gVisor) is the step between, where it is installed.

**Cost.** A container shares the host's kernel, so a kernel bug can still let code out, and whoever
may use Docker's socket is root on the machine. If the process is killed in the middle, or Docker
stops answering, a container can stay; each has the label `meshloop.sandbox`. Every test
run checks the exact command line and the clean-up with a stand-in for Docker. One test runs real
containers, only when `MESHLOOP_DOCKER_TESTS=1` asks for it. The `security` workflow asks
(2026-12-27), through `proofs.py --check --env docker`, which fails when the test skips.

## Open items

1. Model calls. `OpenAICompatible` builds its own `httpx.AsyncClient`, which honours the
   environment's proxies, and takes a `transport=` only for tests. Its base URL is set in
   code, not by the model, so the risk is lower; a `client=` option or a policy belongs to
   the provider lane.
2. The Anthropic provider sends through the Anthropic SDK on httpx2, which `meshloop.net`
   does not wrap.
3. Done on 2026-12-27: the MCP client's HTTP transport takes `guarded_transport(policy)`. Still open
   there: a refusal in the middle of a side effect's `tools/call` ends as `outcome_unknown`, although
   nothing was sent. That is safe, and pauses the run for nothing.
4. Redirects and side effects. With `follow_redirects=True`, the hops before a refused hop
   were sent, so a side-effecting tool keeps httpx's default, `follow_redirects=False`. The
   guard cannot tell the runner that an earlier hop of the same call was sent; doing that
   would change ADR 0007 J's walk, though it needs no new event or field.
5. Proxies: a product that must send through a proxy needs a guard that checks the proxy's
   CONNECT target, or a proxy that enforces the list itself.
6. `net.py` imports httpcore and anyio, which httpx 0.27-0.29 depend on. The merge declares
   them in `pyproject.toml` with httpx's own bounds (`httpcore==1.*`, `anyio`), which
   changes no version any install resolves today; if a later httpx drops httpcore,
   `import meshloop.net` still works and `guarded_client` refuses the transport (section A).
   Bounding httpx below 1.0 as well is the owner's call.
7. Happy Eyeballs (section C).
8. `RedactSecrets` has nothing left to do for meshloop's own tool runner, which masks every result
   before it is cut. Keep it for other toolboxes, or drop it before 1.0?
9. The run could keep each result's prepared text, so that a
   check costs only what is new.
10. Done: a CI job with Docker for the sandbox's real test. It first ran on 2026-12-29, and the
    container held. It uses the image by its tag, not its digest.
11. Done on 2026-12-29: `.github/ci-lock.txt`, the hash lock that the `locked` job installs from. To
    renew it, copy what `scripts/ci_lock.py` prints, which the `audit` job shows in its log. Without
    the file a push only says so on the run's page, and the weekly run of the job fails.
12. Releases are not signed. That needs the owner's PyPI account (trusted publishing, which signs
    each file with the identity of the workflow that built it).

## Decision (owner)

> A: the choice above (where the guard sits): default taken 2026-12-25, owner to confirm.
> B: the choice above (what a policy allows): default taken 2026-12-25, owner to confirm.
> C: the choice above (addresses and DNS): default taken 2026-12-25, owner to confirm.
> D: the choice above (proxies, mounts and transports): default taken 2026-12-25, owner to confirm.
> E: the choice above (the error): default taken 2026-12-25, owner to confirm.
> F: the choice above (names): default taken 2026-12-25, owner to confirm.
> G: the choice above (the threat model page): default taken 2026-12-25, owner to confirm.
> H: the choice above (what is redacted, and where): default taken 2026-12-26, owner to confirm.
> I: the choice above (the secret registry): default taken 2026-12-26, owner to confirm.
> J: the choice above (the taint gate; judged from the log only, and absent it changes nothing):
> default taken 2026-12-26, owner to confirm.
> J, value mode stays the default, with the two new questions, and the gate stays opt-in for an
> existing agent while the README's starting setup turns it on: default taken 2026-12-27, owner to
> confirm.
> J, an untrusted MCP server's descriptions are outside text from the first turn, one plain word in
> them is no sign of a copy, and a call with nothing to check asks because of them alone: default
> taken 2026-12-27, owner to confirm.
> J, run mode asks about a read-only tool with a URL argument that `sinks=` does not name: default
> taken 2026-12-27, owner to confirm.
> J, what an untrusted MCP server says of its tools stays outside text when it changes the tool while
> a run waits, and counts for the agent that the run hands a task to: default taken 2026-12-27, owner
> to confirm.
> J, an agent that reads outside text and acts without asking logs one warning: default taken
> 2026-12-27, owner to confirm.
> K: the choice above (marking outside text): default taken 2026-12-26, owner to confirm.
> L: the choice above (the sandbox: Docker, opt-in, the caller's image): default taken 2026-12-26,
> owner to confirm.
> The `security` workflow (a dependency audit that fails the build, an install by hashes, the sandbox
> in real containers) runs on each push and once a week: default taken 2026-12-27, owner to confirm.

## Consequences

- New: `src/meshloop/net.py`, `tests/sdk/test_net.py`, `THREAT_MODEL.md`,
  `tests/sdk/test_threat_model.py`. At the merge, `EgressDenied` moves to `errors.py`, this
  record's row joins `adr/README.md`, httpcore and anyio join the declared dependencies,
  and three proof rows join `PROOFS.md`.
- No event, field, stop reason or exported name changes; golden-v1 is untouched, and ADR
  0009 needs nothing from this part.
- A product fetches every URL the model can influence through `guarded_client`, and keeps
  `follow_redirects=False` for side effects.
- New on 2026-12-26: `src/meshloop/_redact.py`, `secrets.py`, `guard.py` and `sandbox.py`, each with
  its tests. Their names stay in their modules, and `import meshloop` loads none of the last three.
  More kinds of secret than before become `***` in a tool's error.
- New on 2026-12-27: `tests/injection/` and its table, `.github/workflows/security.yml`,
  `scripts/ci_lock.py`, `meshloop.net.guarded_transport`, `meshloop.guard.visible`. An agent that has
  a gate asks more often: about addresses nobody wrote, calls with nothing to check, and values from
  an untrusted MCP server's descriptions. No event, field or fingerprint changes, and no name in
  `meshloop.__all__`.
- A product registers its secrets before the first run, and gives code from strangers a stronger
  runtime than Docker's default.
