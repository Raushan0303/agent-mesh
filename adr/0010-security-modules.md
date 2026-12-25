# 0010: Security modules: the egress guard and the threat model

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
The taint gate (L-C14), untrusted marking (L-C15), the sandbox (L-S3) and the secret registry
(L-S4) add their sections when they merge. ADR 0009 owns every name, field, event and the
decision order; this part adds none of them: no event, no field, and no name in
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
`ToolFailure("blocked", str(exc))` itself, when none of its requests was sent.

## F. Names

**Choice.** `EgressPolicy`, `guarded_client` and `EgressDenied` live in `meshloop.net`, and
`import meshloop` does not import it. `meshloop.__all__` does not change.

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

## Open items

1. Model calls. `OpenAICompatible` builds its own `httpx.AsyncClient`, which honours the
   environment's proxies, and takes a `transport=` only for tests. Its base URL is set in
   code, not by the model, so the risk is lower; a `client=` option or a policy belongs to
   the provider lane.
2. The Anthropic provider sends through the Anthropic SDK on httpx2, which `meshloop.net`
   does not wrap.
3. The MCP client's HTTP transport (L-W4, ADR 0002) should take the guard.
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

## Decision (owner)

> A: the choice above (where the guard sits): default taken 2026-12-25, owner to confirm.
> B: the choice above (what a policy allows): default taken 2026-12-25, owner to confirm.
> C: the choice above (addresses and DNS): default taken 2026-12-25, owner to confirm.
> D: the choice above (proxies, mounts and transports): default taken 2026-12-25, owner to confirm.
> E: the choice above (the error): default taken 2026-12-25, owner to confirm.
> F: the choice above (names): default taken 2026-12-25, owner to confirm.
> G: the choice above (the threat model page): default taken 2026-12-25, owner to confirm.

## Consequences

- New: `src/meshloop/net.py`, `tests/sdk/test_net.py`, `THREAT_MODEL.md`,
  `tests/sdk/test_threat_model.py`. At the merge, `EgressDenied` moves to `errors.py`, this
  record's row joins `adr/README.md`, httpcore and anyio join the declared dependencies,
  and three proof rows join `PROOFS.md`.
- No event, field, stop reason or exported name changes; golden-v1 is untouched, and ADR
  0009 needs nothing from this part.
- A product fetches every URL the model can influence through `guarded_client`, and keeps
  `follow_redirects=False` for side effects.
