"""Egress control: an httpx client that reaches only the hosts you list.

A tool that fetches a URL the model chose can be steered anywhere: to the cloud metadata
service at 169.254.169.254, to a database on the private network, to a server that collects
whatever the agent sends it. ``guarded_client`` returns an ordinary httpx client that sends a
request only when its ``EgressPolicy`` allows it::

    from meshloop.net import EgressPolicy, guarded_client

    policy = EgressPolicy(["api.supplier.com", "*.cdn.supplier.com"])
    client = guarded_client(policy)               # an httpx.AsyncClient
    blocking = guarded_client(policy, sync=True)  # an httpx.Client

    @tool
    async def fetch_page(url: str) -> str:
        \"\"\"The text of a page on the supplier's site.\"\"\"
        response = await client.get(url)  # EgressDenied for any other host
        return response.text

A library that makes its own ``httpx.AsyncClient`` takes the guard as its transport. For an MCP
server, whose sign-in may send requests to addresses that the server names::

    StreamableHTTP(url, transport=guarded_transport(EgressPolicy(["mcp.supplier.com"])))

The guard is the client's transport, and every request goes through it: each redirect hop,
each streamed request, each request an auth flow makes, whatever base_url, headers or event
hooks the client has. The guard copies each request, checks the copy and sends the copy, so
what it checked is what goes out, whatever other code does to the request it was given.
Before a request is sent, the guard checks:

* the scheme: https only, unless the policy lists http too;
* that no user name or password comes before the host (``https://api.supplier.com@evil.test``
  goes to evil.test);
* the host, exactly, in the lower case and IDNA encoding httpx sends, one final dot removed
  (``*.supplier.com`` allows the subdomains of supplier.com, not supplier.com itself);
* the port: the scheme's own (443, 80) unless the entry names one;
* an IP address only when the policy lists it, in dotted decimal: to the operating system,
  ``2130706433``, ``0x7f000001`` and ``127.1`` all mean 127.0.0.1;
* exactly one Host header, naming the host and port the request goes to;
* no request extension but ``timeout``: ``target`` sends another request line, such as an
  absolute-form URL; ``sni_hostname`` names another host to TLS; a ``trace`` callback gets
  the request as it is sent, and could change its Host header, request line and TLS name.

Then, for each new connection, the name is looked up once, every address it has must be
public (not loopback, private, link-local like 169.254.169.254, or reserved), and the
connection is made to an address that was checked, so a DNS answer that changes in between
(DNS rebinding) cannot move it. ``allow_private=True`` lets allowed names reach private
addresses; an address the policy lists is always allowed. Proxies are never used: the
environment's (``HTTP_PROXY`` and the rest) are ignored, and ``proxy=``, ``mounts=`` and
``trust_env=True`` are refused.

A refused request raises ``EgressDenied`` before any byte of it is sent. It is not a
``ToolFailure``: a tool that lets it out gives the model ``Error (exception): EgressDenied:
...``, and a side effect whose first request timed out still has an unknown outcome (ADR
0007 J). It is not an httpx error either: ``except httpx.HTTPError`` does not catch it.

Limits. The guard covers the clients it makes: a tool that builds its own client, or uses
another library, is not covered. With ``follow_redirects=True``, the hops before a refused
hop were sent: a POST that a server answered with a redirect to another host did reach that
server. A transport of your own (``transport=``) gets the request checks, and the address
checks only when it is httpx's own ``HTTPTransport``. A name's addresses are tried one after
another, each within the connect timeout, where httpcore's own async backend races them.
ADR 0010 gives the reasons.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from collections.abc import Callable, Iterable
from types import TracebackType
from typing import Any, Literal, Self, overload

import httpcore
import httpx
from anyio import fail_after, getaddrinfo, to_thread  # httpx's own dependency, as httpcore's

from .errors import ConfigError, EgressDenied

__all__ = ["EgressDenied", "EgressPolicy", "guarded_client", "guarded_transport"]

_Address = ipaddress.IPv4Address | ipaddress.IPv6Address
_Resolver = Callable[[str, int], Iterable[str]]

_DEFAULT_PORTS = {"http": 80, "https": 443}

# The request extensions that leave a request going where its URL says: only "timeout",
# which httpx sets on every request. Any other key is refused, one a later httpcore adds
# included: "target" sends another request line (an absolute-form URL makes a server that
# proxies forward the request), "sni_hostname" names another host in the TLS handshake,
# "trace" is called with httpcore's live request and connection options, so it can change
# the Host header, the request line and the TLS name after the check, and the guard cannot
# vouch for a key it does not know.
_EXTENSIONS = frozenset({"timeout"})
_EXTENSION_RISKS = {
    "target": "which sends a request line other than the URL's path",
    "sni_hostname": "which names another host in the TLS handshake",
    "trace": "which is handed the request as it is sent, and can change where it goes after "
    "the check",
}

# Client options that would send requests around the guard.
_REFUSED_OPTIONS = {
    "proxy": "a proxy would make the connections, out of the guard's sight",
    "proxies": "a proxy would make the connections, out of the guard's sight",
    "mounts": "a mounted transport would send requests around the guard",
    "app": "an app would answer requests around the guard",
}
# Options for the transport guarded_client makes when it is given none.
_TRANSPORT_OPTIONS = ("verify", "cert", "http1", "http2", "limits")

_LABEL = re.compile(r"[a-z0-9_-]{1,63}")
# A last label that an IPv4 parser reads as a number (WHATWG's "ends in a number").
_NUMBER = re.compile(r"[0-9]+|0x[0-9a-f]*")

_NOT_PUBLIC_V4 = tuple(
    ipaddress.IPv4Network(network)
    for network in (
        "0.0.0.0/8",  # "this network": a connection to 0.0.0.0 reaches this machine
        "10.0.0.0/8",  # private
        "100.64.0.0/10",  # shared address space (carrier-grade NAT)
        "127.0.0.0/8",  # loopback
        "169.254.0.0/16",  # link-local: the cloud metadata service is 169.254.169.254
        "172.16.0.0/12",  # private
        "192.0.0.0/24",  # IETF protocol assignments
        "192.0.2.0/24",  # documentation
        "192.88.99.0/24",  # 6to4 relays
        "192.168.0.0/16",  # private
        "198.18.0.0/15",  # benchmarking
        "198.51.100.0/24",  # documentation
        "203.0.113.0/24",  # documentation
        "224.0.0.0/4",  # multicast
        "240.0.0.0/4",  # reserved, and the broadcast address
    )
)
# IPv6 has public addresses only in 2000::/3, which leaves out loopback, unique-local,
# link-local, multicast and the rest. Inside it, these are not public either.
_GLOBAL_V6 = ipaddress.IPv6Network("2000::/3")
_NOT_PUBLIC_V6 = tuple(
    ipaddress.IPv6Network(network)
    for network in (
        "2001::/23",  # IETF protocol assignments, Teredo among them
        "2001:db8::/32",  # documentation
        "3fff::/20",  # documentation
    )
)
_NAT64 = ipaddress.IPv6Network("64:ff9b::/96")  # an IPv4 address, reached through NAT64


class _BadHost(Exception):
    """A host that no entry can allow, and why."""

    def __init__(self, reason: str, why: str) -> None:
        super().__init__(why)
        self.reason = reason
        self.why = why


class EgressPolicy:
    """Where a guarded client may send requests: an allow list, and nothing else.

    ``allow``: the hosts, each with a port when it is not the scheme's own:

    * ``"api.example.com"``: that host, exactly, on port 443 for https and 80 for http.
      Upper case and Unicode are encoded the way httpx encodes a URL's host, so
      ``"B\\u00fccher.example"`` and ``"xn--bcher-kva.example"`` are the same entry;
    * ``"api.example.com:8443"``: that host on that port only;
    * ``"*.example.org"``: every subdomain of example.org, at any depth, but not
      example.org itself;
    * ``"93.184.215.14"``, ``"[2001:db8::1]:8443"``: an IP address, the only way an address
      is allowed. IPv4 is written in dotted decimal, IPv6 in brackets.

    ``schemes``: ``("https",)``, unless you list ``"http"`` too. ``allow_private``: let an
    allowed name resolve to a loopback, private, link-local or reserved address, for an
    internal service; when it is off, a name that resolves to one is refused.
    ``resolver``: how a name is looked up, ``(host, port) -> addresses``; the default asks
    the operating system (``socket.getaddrinfo``; an async client asks through anyio, as
    httpcore does, within the connect timeout, and a cancel stops the wait), and tests give
    their own, which an async client calls on a worker thread.

    ``check(url)`` applies the URL rules without sending anything.
    """

    __slots__ = ("_allow", "_allow_private", "_exact", "_resolver", "_schemes", "_wildcards")

    def __init__(
        self,
        allow: Iterable[str],
        *,
        schemes: Iterable[str] = ("https",),
        allow_private: bool = False,
        resolver: _Resolver | None = None,
    ) -> None:
        if isinstance(allow, (str, bytes)):
            raise ConfigError(f"allow is a list of hosts: EgressPolicy([{allow!r}])")
        if isinstance(schemes, (str, bytes)):
            raise ConfigError(f"schemes is a list: schemes=({schemes!r},)")
        chosen = tuple(dict.fromkeys(str(scheme).lower() for scheme in schemes))
        if not chosen or any(scheme not in _DEFAULT_PORTS for scheme in chosen):
            raise ConfigError(f"schemes must be 'https', 'http' or both, not {chosen!r}")
        if not isinstance(allow_private, bool):
            raise ConfigError(f"allow_private must be True or False, not {allow_private!r}")
        if resolver is not None and not callable(resolver):
            raise ConfigError("resolver must be a function (host, port) -> addresses")
        exact: dict[str, set[int | None]] = {}
        wildcards: list[tuple[str, int | None]] = []
        written: list[str] = []
        for item in allow:
            wildcard, host, port = _entry(item)
            if wildcard:
                wildcards.append((host, port))
            else:
                exact.setdefault(host, set()).add(port)
            written.append(_written(wildcard, host, port))
        self._allow = tuple(dict.fromkeys(written))
        self._exact = {host: frozenset(ports) for host, ports in exact.items()}
        self._wildcards = tuple(dict.fromkeys(wildcards))
        self._schemes = chosen
        self._allow_private = allow_private
        self._resolver: _Resolver = resolver if resolver is not None else _system_resolver

    @property
    def allow(self) -> tuple[str, ...]:
        """The entries as the guard reads them: lower case, IDNA-encoded."""
        return self._allow

    @property
    def schemes(self) -> tuple[str, ...]:
        return self._schemes

    @property
    def allow_private(self) -> bool:
        return self._allow_private

    def __repr__(self) -> str:
        return (
            f"EgressPolicy(allow={self._allow!r}, schemes={self._schemes!r}, "
            f"allow_private={self._allow_private!r})"
        )

    def check(self, url: httpx.URL | str) -> None:
        """Raise ``EgressDenied`` unless ``url`` passes the URL rules: the scheme, no user
        name or password, the host and the port. It sends nothing and looks nothing up, so
        a request to a URL that passes can still be refused for the addresses its host
        resolves to, or for its headers."""
        self._check_url(url if isinstance(url, httpx.URL) else httpx.URL(url))

    # ---- Before a request is sent ------------------------------------------------------

    def _check_request(self, request: httpx.Request) -> None:
        url = request.url
        self._check_url(url)
        shown = _shown(url)
        hosts = request.headers.get_list("host")
        if len(hosts) != 1 or not _same_authority(hosts[0], url):
            raise EgressDenied(
                f"{shown} is not allowed: its Host header names another host or port",
                reason="header",
                url=shown,
            )
        for key in request.extensions:
            if key not in _EXTENSIONS:
                why = _EXTENSION_RISKS.get(
                    key, "which the guard does not know, so it cannot tell what it changes"
                )
                raise EgressDenied(
                    f"{shown} is not allowed: the request sets the {key!r} extension, {why}",
                    reason="extension",
                    url=shown,
                )

    def _check_url(self, url: httpx.URL) -> None:
        shown = _shown(url)
        if url.scheme not in self._schemes:
            raise EgressDenied(
                f"{shown} is not allowed: the scheme {url.scheme[:20]!r} is not on the policy",
                reason="scheme",
                url=shown,
            )
        if url.userinfo:
            raise EgressDenied(
                f"{shown} is not allowed: the URL has a user name or password before its "
                "host, which can hide the host it really goes to",
                reason="userinfo",
                url=shown,
            )
        kind, host = self._parsed(url.raw_host.decode("ascii", "replace"), shown)
        port = url.port if url.port is not None else _DEFAULT_PORTS[url.scheme]
        self._check_host(kind, host, port, (_DEFAULT_PORTS[url.scheme],), shown)

    def _check_host(
        self, kind: str, host: str, port: int, default_ports: Iterable[int], shown: str
    ) -> None:
        ports = set(self._exact.get(host, ()))
        if kind == "name":
            ports.update(p for suffix, p in self._wildcards if host.endswith("." + suffix))
        if not ports:
            if kind == "ip":
                why = "the address is not on the allow list"
                raise EgressDenied(f"{shown} is not allowed: {why}", reason="address", url=shown)
            why = "the host is not on the allow list"
            raise EgressDenied(f"{shown} is not allowed: {why}", reason="host", url=shown)
        if port in ports or (None in ports and port in default_ports):
            return
        why = "the port is not on the allow list for this host"
        raise EgressDenied(f"{shown} is not allowed: {why}", reason="port", url=shown)

    @staticmethod
    def _parsed(host: str, shown: str) -> tuple[str, str]:
        try:
            return _parse_host(host)
        except _BadHost as bad:
            message = f"{shown} is not allowed: {bad.why}"
            raise EgressDenied(message, reason=bad.reason, url=shown) from None

    # ---- When a connection is made ------------------------------------------------------

    def _connect_target(self, host: str, port: int) -> str | None:
        """Check a connection the pool is about to make: the address to connect to when
        ``host`` is an IP address, None when it is a name to look up."""
        shown = _authority(host, port)
        kind, value = self._parsed(host, shown)
        defaults = [_DEFAULT_PORTS[scheme] for scheme in self._schemes]
        self._check_host(kind, value, port, defaults, shown)
        return value if kind == "ip" else None

    def _lookup(self, host: str, port: int) -> list[str]:
        """The resolver's answers for ``host``. A lookup that fails is a ConnectError, the
        error httpx gives for one: nothing was sent."""
        try:
            return list(self._resolver(host, port))
        except OSError as exc:
            raise httpcore.ConnectError(f"cannot look up {host!r}: {exc}") from exc

    def _addresses(self, host: str, port: int, answers: Iterable[object]) -> list[str]:
        """The addresses a connection to ``host`` may use: every answer, once each, when
        each is public or listed. One answer that is not refuses the name: a name that
        resolves to a public and a private address is a rebinding attack's usual shape."""
        shown = _authority(host, port)
        addresses: list[str] = []
        for answer in answers:
            try:
                if not isinstance(answer, str):
                    raise ValueError(answer)
                ip = ipaddress.ip_address(answer)
            except ValueError:
                why = f"the resolver gave {str(answer)[:60]!r}, which is not an IP address"
                raise EgressDenied(
                    f"{shown} is not allowed: {why}", reason="address", url=shown
                ) from None
            if not (self._allow_private or _public(ip) or _canonical(ip) in self._exact):
                why = "the name resolves to a loopback, private, link-local or reserved address"
                raise EgressDenied(f"{shown} is not allowed: {why}", reason="address", url=shown)
            if str(ip) not in addresses:
                addresses.append(str(ip))
        if not addresses:
            raise httpcore.ConnectError(f"{host!r} has no address")
        return addresses


# ---- The client --------------------------------------------------------------------------


@overload
def guarded_client(
    policy: EgressPolicy,
    *,
    sync: Literal[False] = False,
    transport: httpx.AsyncBaseTransport | None = None,
    **options: Any,
) -> httpx.AsyncClient: ...


@overload
def guarded_client(
    policy: EgressPolicy,
    *,
    sync: Literal[True],
    transport: httpx.BaseTransport | None = None,
    **options: Any,
) -> httpx.Client: ...


def guarded_client(
    policy: EgressPolicy,
    *,
    sync: bool = False,
    transport: httpx.AsyncBaseTransport | httpx.BaseTransport | None = None,
    **options: Any,
) -> httpx.AsyncClient | httpx.Client:
    """An httpx client that sends only the requests ``policy`` allows, and raises
    ``EgressDenied`` before it sends any other: an ``httpx.AsyncClient``, or an
    ``httpx.Client`` with ``sync=True``.

    ``options`` go to the client (``timeout``, ``headers``, ``base_url``,
    ``follow_redirects``, ``event_hooks``, ``auth``...); ``verify``, ``cert``, ``http1``,
    ``http2`` and ``limits`` go to the transport it makes. ``proxy``, ``proxies``,
    ``mounts``, ``app`` and ``trust_env=True`` are refused with ``ConfigError``: each would
    send requests around the guard, and the environment's proxies are never used.

    ``transport``: your own, such as ``httpx.MockTransport`` in tests, or an
    ``httpx.AsyncHTTPTransport(retries=2)``. Every request still goes through the checks;
    the address checks come with httpx's own ``HTTPTransport`` and ``AsyncHTTPTransport``,
    which must be new (no connection made yet) and not send through a proxy.
    """
    if not isinstance(policy, EgressPolicy):
        raise ConfigError(f"guarded_client needs an EgressPolicy, not {type(policy).__name__}")
    for name, why in _REFUSED_OPTIONS.items():
        if name in options:
            raise ConfigError(f"guarded_client refuses {name}=: {why}")
    if options.pop("trust_env", False) is not False:
        raise ConfigError(
            "guarded_client refuses trust_env=True: proxies from the environment would send "
            "requests around the guard"
        )
    made = {name: options.pop(name) for name in _TRANSPORT_OPTIONS if name in options}
    if transport is not None and made:
        raise ConfigError(
            f"{', '.join(made)} would go to the transport guarded_client makes: with "
            "transport=, set them on your transport"
        )
    if sync:
        if transport is None:
            transport = httpx.HTTPTransport(**made)
        if not isinstance(transport, httpx.BaseTransport):
            raise ConfigError("sync=True needs an httpx.BaseTransport, such as httpx.HTTPTransport")
        if isinstance(transport, httpx.HTTPTransport):
            _check_connections(policy, transport)
        return httpx.Client(transport=_SyncGuard(policy, transport), trust_env=False, **options)
    if transport is None:
        transport = httpx.AsyncHTTPTransport(**made)
    if not isinstance(transport, httpx.AsyncBaseTransport):
        raise ConfigError(
            "an async client needs an httpx.AsyncBaseTransport; for httpx.Client, sync=True"
        )
    guard = guarded_transport(policy, transport=transport)
    return httpx.AsyncClient(transport=guard, trust_env=False, **options)


def guarded_transport(
    policy: EgressPolicy, *, transport: httpx.AsyncBaseTransport | None = None
) -> httpx.AsyncBaseTransport:
    """The guard of ``guarded_client`` on its own, for code that makes its own
    ``httpx.AsyncClient`` and takes a transport, such as ``meshloop.mcp.StreamableHTTP``. Every
    request of that client passes the same checks. Prefer ``guarded_client`` where you make the
    client: it also refuses the options that go round a transport (``mounts=``, ``proxy=``).

    ``transport``: as for ``guarded_client``; None makes httpx's own, with its defaults. Each
    client needs a guard of its own, since closing the client closes it."""
    if not isinstance(policy, EgressPolicy):
        raise ConfigError(f"guarded_transport needs an EgressPolicy, not {type(policy).__name__}")
    if transport is None:
        transport = httpx.AsyncHTTPTransport()
    if not isinstance(transport, httpx.AsyncBaseTransport):
        raise ConfigError("guarded_transport needs an httpx.AsyncBaseTransport")
    if isinstance(transport, httpx.AsyncHTTPTransport):
        _check_async_connections(policy, transport)
    return _AsyncGuard(policy, transport)


def _own_copy(request: httpx.Request) -> httpx.Request:
    """A copy of ``request`` that only the guard holds, made before the check: the guard
    checks the copy and sends it, so code that holds the caller's request (another task while
    this one waits for its connection, another thread) cannot change what goes out after the
    check. httpcore keeps the extensions dict it is given, not a copy, and reads ``trace``
    from it at each step of sending: a callback added to the caller's dict during the lookup
    would otherwise run, and could rewrite the request line and the Host header. The URL
    cannot change; the headers and the extensions are new containers; the body stream is the
    same object, and a body already read is read again from memory, so a transport of your
    own can still read ``request.content``."""
    own = httpx.Request(
        request.method,
        request.url,
        headers=request.headers,
        stream=request.stream,
        extensions=dict(request.extensions),  # httpx 0.27 keeps the dict it is given
    )
    if hasattr(request, "_content"):  # read already: its stream is an in-memory ByteStream
        own.read()
    return own


class _AsyncGuard(httpx.AsyncBaseTransport):
    """An async guarded client's transport: it checks its own copy of each request, then
    hands that copy to the transport under it."""

    def __init__(self, policy: EgressPolicy, inner: httpx.AsyncBaseTransport) -> None:
        self._policy = policy
        self._inner = inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        own = _own_copy(request)
        self._policy._check_request(own)
        return await self._inner.handle_async_request(own)

    async def __aenter__(self) -> Self:
        await self._inner.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_value: BaseException | None = None,
        traceback: TracebackType | None = None,
    ) -> None:
        await self._inner.__aexit__(exc_type, exc_value, traceback)

    async def aclose(self) -> None:
        await self._inner.aclose()


class _SyncGuard(httpx.BaseTransport):
    """A sync guarded client's transport: it checks its own copy of each request, then
    hands that copy to the transport under it."""

    def __init__(self, policy: EgressPolicy, inner: httpx.BaseTransport) -> None:
        self._policy = policy
        self._inner = inner

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        own = _own_copy(request)
        self._policy._check_request(own)
        return self._inner.handle_request(own)

    def __enter__(self) -> Self:
        self._inner.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_value: BaseException | None = None,
        traceback: TracebackType | None = None,
    ) -> None:
        self._inner.__exit__(exc_type, exc_value, traceback)

    def close(self) -> None:
        self._inner.close()


# ---- Connections -------------------------------------------------------------------------
#
# The address checks sit in the network backend of the transport's connection pool, the one
# place every new connection goes through. They reach into httpx's and httpcore's private
# parts (a transport's ``_pool``, a pool's ``_network_backend``), so each step checks what
# it finds and refuses the transport when it is not what httpx 0.27 to 0.29 and httpcore 1
# have: the guard never runs without its address checks.

_PROXIES = (
    httpcore.AsyncHTTPProxy,
    httpcore.AsyncSOCKSProxy,
    httpcore.HTTPProxy,
    httpcore.SOCKSProxy,
)
_UNKNOWN_TRANSPORT = (
    "meshloop.net cannot check the connections of this httpx transport: its connection pool "
    "is not where httpx 0.27 to 0.29 keep it"
)


def _usable_pool(transport: httpx.HTTPTransport | httpx.AsyncHTTPTransport) -> object:
    pool = getattr(transport, "_pool", None)
    if isinstance(pool, _PROXIES):
        raise ConfigError(
            "guarded_client refuses a transport that sends through a proxy: the proxy would "
            "make the connections, out of the guard's sight"
        )
    connections = getattr(pool, "connections", None)
    if isinstance(connections, list) and connections:
        raise ConfigError(
            "guarded_client needs a transport that has made no connection yet: the guard "
            "checks each connection as it is made"
        )
    if isinstance(getattr(pool, "_network_backend", None), (_CheckedBackend, _CheckedAsyncBackend)):
        raise ConfigError("this transport belongs to a guarded client already: make one for each")
    return pool


def _check_connections(policy: EgressPolicy, transport: httpx.HTTPTransport) -> None:
    pool = _usable_pool(transport)
    if not isinstance(pool, httpcore.ConnectionPool) or not isinstance(
        getattr(pool, "_network_backend", None), httpcore.NetworkBackend
    ):
        raise ConfigError(_UNKNOWN_TRANSPORT)
    pool._network_backend = _CheckedBackend(policy, pool._network_backend)


def _check_async_connections(policy: EgressPolicy, transport: httpx.AsyncHTTPTransport) -> None:
    pool = _usable_pool(transport)
    if not isinstance(pool, httpcore.AsyncConnectionPool) or not isinstance(
        getattr(pool, "_network_backend", None), httpcore.AsyncNetworkBackend
    ):
        raise ConfigError(_UNKNOWN_TRANSPORT)
    pool._network_backend = _CheckedAsyncBackend(policy, pool._network_backend)


class _CheckedAsyncBackend(httpcore.AsyncNetworkBackend):
    """A pool's network backend with the address checks in front: each connection goes to
    an address that was checked, never to a name looked up again after the check."""

    def __init__(self, policy: EgressPolicy, inner: httpcore.AsyncNetworkBackend) -> None:
        self._policy = policy
        self._inner = inner

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,  # noqa: ASYNC109 (httpcore's interface)
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        address = self._policy._connect_target(host, port)
        if address is not None:
            addresses = [address]
        else:
            answers = await self._lookup(host, port, within=timeout)
            addresses = self._policy._addresses(host, port, answers)
        failure: httpcore.ConnectError | httpcore.ConnectTimeout | None = None
        for each in addresses:
            try:
                return await self._inner.connect_tcp(
                    each,
                    port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                failure = exc  # nothing was sent: try the next address
        raise failure or httpcore.ConnectError(f"cannot connect to {host!r}")

    async def _lookup(self, host: str, port: int, *, within: float | None) -> list[str]:
        """The policy's lookup, made as httpcore makes its own: through anyio, ``within`` the
        connect timeout, and a cancel stops the wait at once (the lookup's thread finishes
        on its own). A resolver given to the policy is a plain function, so it runs on a
        worker thread, and a cancel waits for it to return."""
        try:
            with fail_after(within):
                if self._policy._resolver is not _system_resolver:
                    return await to_thread.run_sync(self._policy._lookup, host, port)
                infos = await getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except TimeoutError as exc:
            message = f"looking {host!r} up took longer than {within} s"
            raise httpcore.ConnectTimeout(message) from exc
        except OSError as exc:
            raise httpcore.ConnectError(f"cannot look up {host!r}: {exc}") from exc
        return [str(info[4][0]) for info in infos]

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,  # noqa: ASYNC109 (httpcore's interface)
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        raise _unix_socket()

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


class _CheckedBackend(httpcore.NetworkBackend):
    """``_CheckedAsyncBackend`` for a sync pool."""

    def __init__(self, policy: EgressPolicy, inner: httpcore.NetworkBackend) -> None:
        self._policy = policy
        self._inner = inner

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.NetworkStream:
        address = self._policy._connect_target(host, port)
        if address is not None:
            addresses = [address]
        else:
            addresses = self._policy._addresses(host, port, self._policy._lookup(host, port))
        failure: httpcore.ConnectError | httpcore.ConnectTimeout | None = None
        for each in addresses:
            try:
                return self._inner.connect_tcp(
                    each,
                    port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                failure = exc  # nothing was sent: try the next address
        raise failure or httpcore.ConnectError(f"cannot connect to {host!r}")

    def connect_unix_socket(
        self, path: str, timeout: float | None = None, socket_options: Iterable[Any] | None = None
    ) -> httpcore.NetworkStream:
        raise _unix_socket()

    def sleep(self, seconds: float) -> None:
        self._inner.sleep(seconds)


def _unix_socket() -> EgressDenied:
    return EgressDenied(
        "a guarded client never connects to a unix socket: it reaches a service on this "
        "machine that no allow-list entry names",
        reason="socket",
    )


# ---- Hosts and addresses -----------------------------------------------------------------


def _system_resolver(host: str, port: int) -> list[str]:
    return [str(info[4][0]) for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]


def _entry(item: object) -> tuple[bool, str, int | None]:
    """One allow-list entry as (wildcard, host, port). ConfigError for one that cannot be
    read, or that would allow more than it seems to."""
    if not isinstance(item, str):
        raise ConfigError(f"an allow-list entry is a string, not {type(item).__name__}")
    text = item.strip()
    if any(mark in text for mark in ("://", "/", "@", "?", "#", "\\")) or any(
        char.isspace() for char in text
    ):
        raise ConfigError(
            f"{item!r}: write a host, and its port when it is not the scheme's own, as in "
            "'api.example.com' or 'api.example.com:8443'"
        )
    if text.startswith("["):
        host, bracket, rest = text[1:].partition("]")
        if not bracket or ":" not in host:
            raise ConfigError(f"{item!r}: an IPv6 address goes in brackets, as in '[2001:db8::1]'")
    elif text.count(":") > 1:
        raise ConfigError(f"{item!r}: an IPv6 address goes in brackets, as in '[2001:db8::1]'")
    else:
        host, colon, port_text = text.partition(":")
        rest = colon + port_text
    port: int | None = None
    if rest:
        digits = rest[1:]
        if (
            rest[0] != ":"
            or not (digits.isascii() and digits.isdigit())
            or not 0 < int(digits) < 65536
        ):
            raise ConfigError(f"{item!r}: a port is a number from 1 to 65535")
        port = int(digits)
    wildcard = host.startswith("*.")
    if wildcard:
        host = host[2:]
    if "*" in host:
        raise ConfigError(f"{item!r}: a '*' can only start an entry, as in '*.example.org'")
    try:
        kind, value = _parse_host(host if ":" in host else _encoded(host))
    except _BadHost as bad:
        raise ConfigError(f"{item!r}: {bad.why}") from None
    if wildcard and (kind == "ip" or "." not in value):
        raise ConfigError(
            f"{item!r}: a '*' stands for the subdomains of a domain of two labels or more, as "
            "in '*.example.org'"
        )
    return wildcard, value, port


def _encoded(host: str) -> str:
    """``host`` as httpx sends it: lower case, IDNA-encoded."""
    if not host:
        raise _BadHost("host", "the entry has no host")
    try:
        return httpx.URL(scheme="https", host=host).raw_host.decode("ascii")
    except (httpx.InvalidURL, UnicodeError, ValueError) as exc:
        raise _BadHost("host", f"the host cannot be encoded: {exc}") from None


def _written(wildcard: bool, host: str, port: int | None) -> str:
    text = ("*." if wildcard else "") + (f"[{host}]" if ":" in host else host)
    return text if port is None else f"{text}:{port}"


def _parse_host(host: str) -> tuple[str, str]:
    """``host`` as the guard compares it: ``("name", name)`` in lower case with one final dot
    removed, or ``("ip", address)`` with an IPv4 address inside an IPv6 one as itself.
    Raises ``_BadHost`` for a host that no entry can allow."""
    host = host.lower()
    if ":" in host:  # httpx gives an IPv6 address without its brackets
        if "%" in host:
            raise _BadHost(
                "address",
                "the host is an IPv6 address with a zone, which names a network "
                "interface of this machine",
            )
        try:
            ip = ipaddress.IPv6Address(host)
        except ValueError:
            raise _BadHost("host", "the host is not a valid IPv6 address") from None
        return "ip", _canonical(ip)
    name = host.removesuffix(".")
    labels = name.split(".")
    if _NUMBER.fullmatch(labels[-1]):
        # The operating system reads a host that ends in a number as an IPv4 address, and
        # reads more than dotted decimal: 2130706433, 0x7f000001, 0x7f.1 and 127.1 are all
        # 127.0.0.1 to it, and parsers differ on forms like 0177.0.0.1. With a final dot,
        # a resolver looks it up as a name instead. Only plain dotted decimal can match.
        if name != host:
            raise _BadHost(
                "address",
                "the host is an IP address with a final dot, which a resolver looks up as a "
                "name instead",
            )
        if not _dotted_decimal(name):
            raise _BadHost(
                "address",
                "the host is an IP address written in a form other than plain dotted "
                "decimal, which parsers read differently",
            )
        return "ip", name
    if not name:
        raise _BadHost("host", "the URL has no host")
    if len(name) > 253 or not all(_LABEL.fullmatch(label) for label in labels):
        raise _BadHost("host", "the host is not a valid name")
    return "name", name


def _dotted_decimal(text: str) -> bool:
    try:
        return str(ipaddress.IPv4Address(text)) == text
    except ValueError:
        return False


def _canonical(ip: _Address) -> str:
    """How an address is compared: an IPv4 address mapped into IPv6 (::ffff:a.b.c.d) is that
    IPv4 address, which is where a connection to it goes."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return str(ip.ipv4_mapped)
    return str(ip)


def _public(ip: _Address) -> bool:
    """Whether ``ip`` is on the public internet. An IPv4 address carried in an IPv6 one
    (mapped, NAT64, 6to4) is judged as itself: ::ffff:169.254.169.254 is the metadata
    service. An IPv4-compatible address (::a.b.c.d, deprecated by RFC 4291) is never public,
    whatever it carries: it lies outside 2000::/3."""
    if isinstance(ip, ipaddress.IPv4Address):
        return not any(ip in network for network in _NOT_PUBLIC_V4)
    if ip.ipv4_mapped is not None:
        return _public(ip.ipv4_mapped)
    if ip in _NAT64:
        return _public(ipaddress.IPv4Address(int(ip) & 0xFFFF_FFFF))
    if ip.sixtofour is not None:
        return _public(ip.sixtofour)
    if ip.scope_id:
        return False
    return ip in _GLOBAL_V6 and not any(ip in network for network in _NOT_PUBLIC_V6)


def _same_authority(value: str, url: httpx.URL) -> bool:
    """Whether a Host header names the host and port ``url`` goes to."""
    value = value.strip(" \t")
    if value.startswith("["):
        host, bracket, rest = value[1:].partition("]")
        if not bracket:
            return False
    else:
        host, colon, port_text = value.partition(":")
        rest = colon + port_text
    port = _DEFAULT_PORTS[url.scheme]
    if rest:
        digits = rest[1:]
        if rest[0] != ":" or not (digits.isascii() and digits.isdigit()):
            return False
        port = int(digits)
    if port != (url.port if url.port is not None else _DEFAULT_PORTS[url.scheme]):
        return False
    try:
        return _parse_host(host) == _parse_host(url.raw_host.decode("ascii", "replace"))
    except _BadHost:
        return False


def _shown(url: httpx.URL) -> str:
    """Where a request was going, for an error message: the scheme, the host and the port,
    never a user name, a password, the path or the query, which can hold secrets."""
    host = url.raw_host.decode("ascii", "replace")
    if len(host) > 120:
        host = host[:120] + "..."
    if ":" in host:
        host = f"[{host}]"
    port = url.port if url.port is not None else _DEFAULT_PORTS.get(url.scheme)
    return f"{url.scheme[:20]}://{host}" + ("" if port is None else f":{port}")


def _authority(host: str, port: int) -> str:
    shown = host[:120] + ("..." if len(host) > 120 else "")
    return f"[{shown}]:{port}" if ":" in shown else f"{shown}:{port}"
