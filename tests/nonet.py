"""Keep a test suite off the network.

Tests talk to fakes (``FakeLLM``, ``httpx.MockTransport``). This fixture makes that a rule: a
test that tries to reach another machine fails at once, instead of passing or hanging depending
on the network it happens to run on. Loopback stays open, because asyncio uses it itself (on
Windows its wake-up pipe is a pair of loopback sockets).

The guard sits on each way out that Python code takes: a connect (TCP, or UDP's), a datagram
sent to an address (``sendto``, ``sendmsg``), every name lookup (``getaddrinfo``, the
``gethostby*`` functions, ``getnameinfo``), and asyncio's own ``sock_connect`` and sends.
asyncio needs its own: Windows' default event loop (the proactor) connects and sends through
the operating system directly, never calling ``socket.connect`` or ``sendto``, and asyncio
skips the name lookup for an IP address. Only a C library that opens its own sockets is out
of its reach.

The error is a ``RuntimeError`` on purpose, not an ``OSError``: code under test handles
connection errors gracefully (the provider turns them into an ``error`` stop), so an ``OSError``
could make an accidental network call look like a passing test.

One exception, for the Postgres journal's tests: a test marked ``integration("postgres")``
may connect to the throwaway database that ``MESHLOOP_PG_DSN`` names, and only there: a
loopback TCP address, at the port of that connection string. libpq opens its sockets in C,
where the ``socket`` patches below cannot see them, so the guard checks psycopg's own first
step instead: the function of ``psycopg.generators`` that a psycopg connection calls before
libpq opens a socket. Which function that is changed within psycopg 3.3 (``connect()`` in
3.3.4 and 3.3.6, ``connect_start()`` in 3.3.11), so the guard does not take it on trust: when
it is imported, it opens a connection with ``psycopg.connect`` and one with
``psycopg.AsyncConnection.connect``, with a stand-in in each candidate's place, and it takes
the first candidate that both reach. If none is reached by both, importing it fails with a
``RuntimeError``, and so does the whole run: a guard on a step that connections skip would
let them through unseen.

Every other psycopg connection fails with ``NetworkBlocked``, whatever the test's marks: to
another machine, to another port, through a unix socket, from a test without the mark, or
with ``MESHLOOP_PG_DSN`` unset or naming another machine. So does one that names a libpq
service (``service=`` in the string, or ``PGSERVICE`` or ``PGSERVICEFILE`` set): a service
file's host and port beat the ones the guard reads. The connection string is never shown,
since it holds a password. (Child processes that such a test starts get the connection
string from it and are not guarded: they are the test's own code.)
"""

from __future__ import annotations

import ipaddress
import os
import socket
import sys
from asyncio import proactor_events, selector_events
from collections.abc import Callable, Sequence
from typing import Any, NoReturn

import pytest

try:
    import psycopg.generators as pg_generators
    from psycopg.conninfo import conninfo_to_dict
except ImportError:  # the postgres extra is not installed: no psycopg connection to guard
    pg_generators = None

_SELECTOR_LOOP = selector_events.BaseSelectorEventLoop
_PROACTOR_LOOP = proactor_events.BaseProactorEventLoop
_PROACTOR_DATAGRAMS = proactor_events._ProactorDatagramTransport

# The real functions, kept before any test patches them.
_REAL_CONNECT = socket.socket.connect
_REAL_CONNECT_EX = socket.socket.connect_ex
_REAL_SENDTO = socket.socket.sendto
_REAL_SENDMSG = getattr(socket.socket, "sendmsg", None)  # Windows has no sendmsg
_REAL_GETADDRINFO = socket.getaddrinfo
_REAL_GETHOSTBYNAME = socket.gethostbyname
_REAL_GETHOSTBYNAME_EX = socket.gethostbyname_ex
_REAL_GETHOSTBYADDR = socket.gethostbyaddr
_REAL_GETNAMEINFO = socket.getnameinfo
_REAL_SELECTOR_SOCK_CONNECT = _SELECTOR_LOOP.sock_connect
_REAL_PROACTOR_SOCK_CONNECT = _PROACTOR_LOOP.sock_connect
_REAL_PROACTOR_SOCK_SENDTO = _PROACTOR_LOOP.sock_sendto
_REAL_PROACTOR_DATAGRAM_SENDTO = _PROACTOR_DATAGRAMS.sendto


class NetworkBlocked(RuntimeError):
    """A test tried to reach another machine."""


def _is_local_host(host: Any, *, any_address: bool = True) -> bool:
    """Whether `host` is this machine: a loopback address, or "localhost" or a name under it,
    in any case and with or without the final dot that makes a name absolute. With
    `any_address`, also the "any" address ("", 0.0.0.0, ::), which a connect or a send takes
    to mean this machine; a reverse lookup of it can ask a DNS server, so lookups by address
    pass False. The final dot is a name's only: "127.0.0.1." is no address but a name, which
    a resolver asks DNS about."""
    if host is None:  # getaddrinfo(None, port) means this machine
        return True
    if isinstance(host, bytes):
        host = host.decode(errors="replace")
    host = str(host).strip("[]").split("%", 1)[0].lower()  # "[::1]", "fe80::1%en0", "LOCALHOST"
    if not host:
        return any_address
    name = host[:-1] if host.endswith(".") else host  # "localhost." is the name "localhost"
    if name == "localhost" or name.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)  # as written: "127.0.0.1." is not an address
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:  # ::ffff:127.0.0.1
        address = address.ipv4_mapped
    return address.is_loopback or (any_address and address.is_unspecified)


def _check(sock: socket.socket, address: Any, action: str) -> None:
    if sock.family == getattr(socket, "AF_UNIX", None):
        return
    host = address[0] if isinstance(address, tuple) and address else address
    if not _is_local_host(host):
        raise NetworkBlocked(f"tests must not use the network: {action} {address!r}")


def _check_lookup(host: Any, *, any_address: bool = True) -> None:
    if not _is_local_host(host, any_address=any_address):
        raise NetworkBlocked(f"tests must not use the network: name lookup for {host!r}")


def _connect(self: socket.socket, address: Any) -> None:
    _check(self, address, "connect to")
    _REAL_CONNECT(self, address)


def _connect_ex(self: socket.socket, address: Any) -> int:
    _check(self, address, "connect to")
    return _REAL_CONNECT_EX(self, address)


def _sendto(self: socket.socket, data: Any, *args: Any) -> int:
    if args:  # sendto(data, address) or sendto(data, flags, address)
        _check(self, args[-1], "send to")
    return _REAL_SENDTO(self, data, *args)


def _sendmsg(self: socket.socket, *args: Any) -> int:
    if len(args) > 3 and args[3] is not None:  # sendmsg(buffers, ancdata, flags, address)
        _check(self, args[3], "send to")
    assert _REAL_SENDMSG is not None
    return _REAL_SENDMSG(self, *args)


def _getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
    _check_lookup(host)
    return _REAL_GETADDRINFO(host, *args, **kwargs)


def _gethostbyname(hostname: Any) -> Any:
    _check_lookup(hostname)
    return _REAL_GETHOSTBYNAME(hostname)


def _gethostbyname_ex(hostname: Any) -> Any:
    _check_lookup(hostname)
    return _REAL_GETHOSTBYNAME_EX(hostname)


def _gethostbyaddr(ip_address: Any) -> Any:
    _check_lookup(ip_address, any_address=False)
    return _REAL_GETHOSTBYADDR(ip_address)


def _getnameinfo(sockaddr: Any, flags: Any) -> Any:
    host = sockaddr[0] if isinstance(sockaddr, tuple) and sockaddr else sockaddr
    _check_lookup(host, any_address=False)
    return _REAL_GETNAMEINFO(sockaddr, flags)


async def _selector_sock_connect(self: Any, sock: socket.socket, address: Any) -> None:
    _check(sock, address, "connect to")
    return await _REAL_SELECTOR_SOCK_CONNECT(self, sock, address)


async def _proactor_sock_connect(self: Any, sock: socket.socket, address: Any) -> None:
    _check(sock, address, "connect to")
    return await _REAL_PROACTOR_SOCK_CONNECT(self, sock, address)


async def _proactor_sock_sendto(self: Any, sock: socket.socket, data: Any, address: Any) -> Any:
    _check(sock, address, "send to")
    return await _REAL_PROACTOR_SOCK_SENDTO(self, sock, data, address)


def _proactor_datagram_sendto(self: Any, data: Any, addr: Any = None) -> None:
    if addr is not None:  # None sends to the address the endpoint connected to
        _check(self._sock, addr, "send to")
    _REAL_PROACTOR_DATAGRAM_SENDTO(self, data, addr)


# ---- The Postgres exception ---------------------------------------------------------------

POSTGRES_DSN = "MESHLOOP_PG_DSN"
_LIBPQ_ENV = {"hostaddr": "PGHOSTADDR", "host": "PGHOST", "port": "PGPORT"}
# libpq reads a service file when it is given a service name, and the file's host and port
# then beat the variables above. So the guard allows no service at all.
_SERVICE_ENV = ("PGSERVICE", "PGSERVICEFILE")


def _postgres_target(conninfo: str) -> tuple[str | None, str]:
    """Where libpq connects for ``conninfo``: (host, port). The host is None for libpq's
    default, a unix socket. A key missing from the string comes from its PG* variable, as
    in libpq."""
    try:
        params = conninfo_to_dict(conninfo)
    except Exception:  # not a connection string: it reaches nowhere allowed
        return None, ""

    def param(name: str) -> str | None:
        value = params[name] if name in params else os.environ.get(_LIBPQ_ENV[name])
        return str(value) if value else None

    return param("hostaddr") or param("host"), param("port") or "5432"


def _names_a_service(conninfo: str) -> bool:
    try:
        return "service" in conninfo_to_dict(conninfo)
    except Exception:  # not a connection string: _postgres_target refuses it
        return False


def _is_unix_socket(host: str | None) -> bool:
    # libpq's default, or a host that starts with "/" (or "@", on Linux): a socket's directory
    return host is None or host.startswith(("/", "@"))


def _is_loopback_tcp(host: str | None) -> bool:
    # loopback only: not the "any" address (0.0.0.0, ::) that a socket connect allows
    return not _is_unix_socket(host) and _is_local_host(host, any_address=False)


def _check_postgres(conninfo: str, marked: bool) -> None:
    host, port = _postgres_target(conninfo)
    where = "a unix socket" if _is_unix_socket(host) else f"{host} port {port}"
    if not marked:
        raise NetworkBlocked(
            f"tests must not use the network: a Postgres connection to {where}. Only a test "
            f"marked integration('postgres') may reach the database that {POSTGRES_DSN} names."
        )
    dsn = os.environ.get(POSTGRES_DSN)
    if not dsn:
        raise NetworkBlocked(f"a Postgres connection to {where}, but {POSTGRES_DSN} is not set")
    for variable in _SERVICE_ENV:
        if os.environ.get(variable):
            raise NetworkBlocked(
                f"a Postgres connection with {variable} set: a service file can send it to "
                "any machine, so the guard allows none. Unset it for the tests."
            )
    if _names_a_service(conninfo) or _names_a_service(dsn):
        raise NetworkBlocked(
            "a Postgres connection string that names a service: a service file can send it "
            "to any machine, so the guard allows none"
        )
    dsn_host, dsn_port = _postgres_target(dsn)
    if not _is_loopback_tcp(dsn_host):
        raise NetworkBlocked(f"{POSTGRES_DSN} must name a database on this machine, over TCP")
    if not _is_loopback_tcp(host) or port != dsn_port:
        raise NetworkBlocked(
            f"tests must not use the network: a Postgres connection to {where}, which is not "
            f"the loopback port that {POSTGRES_DSN} names"
        )


# ---- Where the guard hooks psycopg ------------------------------------------------------

# The candidates for psycopg's first step, newest first. psycopg 3.3.11 calls
# generators.connect_start() (and keeps a generators.connect() that no connection calls);
# 3.3.4 and 3.3.6 call generators.connect(), and have no connect_start().
_HOOKS = ("connect_start", "connect")
# Where the search below connects: a unix socket in a folder that does not exist. A
# connection that a candidate does not stop fails there at once, and touches no network.
_NOWHERE = "host=/nonexistent/meshloop-nonet port=5432 connect_timeout=1"


class _HookSeen(Exception):
    """Raised by the stand-in that _find_hook puts in a candidate's place."""


def _stop_here(*args: Any, **kwargs: Any) -> NoReturn:
    raise _HookSeen


def _sync_connection() -> None:
    import psycopg

    psycopg.connect(_NOWHERE).close()


def _async_connection() -> None:
    import asyncio

    import psycopg

    async def connect() -> None:
        await (await psycopg.AsyncConnection.connect(_NOWHERE)).close()

    loop = asyncio.SelectorEventLoop()  # psycopg's async mode needs one, also on Windows
    try:
        loop.run_until_complete(connect())
    finally:
        loop.close()


_SELF_CHECKS = (_sync_connection, _async_connection)


def _reaches(connection: Callable[[], object]) -> bool:
    try:
        connection()
    except _HookSeen:
        return True
    except Exception:  # it went another way, and failed there
        return False
    return False


def _find_hook(generators: Any, connections: Sequence[Callable[[], object]]) -> str:
    """The first of _HOOKS that every one of ``connections`` (functions that each open a
    psycopg connection) calls: each is opened with a stand-in in the candidate's place,
    which stops it there, and the candidate is put back after. A RuntimeError when there is
    none, because the guard would then let some connection through unseen."""
    psycopg = sys.modules.get("psycopg")
    version = f"psycopg {getattr(psycopg, '__version__', '(unknown version)')}"
    present = [name for name in _HOOKS if callable(getattr(generators, name, None))]
    if not present:
        raise RuntimeError(
            f"tests/nonet.py cannot guard {version}: psycopg.generators has neither "
            "connect_start() nor connect(), the first step of a connection in the psycopg "
            "versions it knows. Teach it this psycopg's first step (_HOOKS)."
        )
    for name in present:
        real = getattr(generators, name)
        setattr(generators, name, _stop_here)
        try:
            if all(_reaches(connection) for connection in connections):
                return name
        finally:
            setattr(generators, name, real)
    tried = " or ".join(f"generators.{name}()" for name in present)
    raise RuntimeError(
        f"tests/nonet.py cannot guard {version}: a connection it opens does not go through "
        f"{tried}, so the guard would not see it. Teach it this psycopg's first step (_HOOKS)."
    )


_HOOK = _find_hook(pg_generators, _SELF_CHECKS) if pg_generators else None
_REAL_HOOK = getattr(pg_generators, _HOOK) if pg_generators and _HOOK else None


def _guarded(marked: bool) -> Callable[..., Any]:
    def first_step(conninfo: str, *args: Any, **kwargs: Any) -> Any:
        _check_postgres(conninfo, marked)
        assert _REAL_HOOK is not None
        return _REAL_HOOK(conninfo, *args, **kwargs)

    return first_step


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    monkeypatch.setattr(socket.socket, "connect", _connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _connect_ex)
    monkeypatch.setattr(socket.socket, "sendto", _sendto)
    if _REAL_SENDMSG is not None:
        monkeypatch.setattr(socket.socket, "sendmsg", _sendmsg)
    monkeypatch.setattr(socket, "getaddrinfo", _getaddrinfo)
    monkeypatch.setattr(socket, "gethostbyname", _gethostbyname)
    monkeypatch.setattr(socket, "gethostbyname_ex", _gethostbyname_ex)
    monkeypatch.setattr(socket, "gethostbyaddr", _gethostbyaddr)
    monkeypatch.setattr(socket, "getnameinfo", _getnameinfo)
    monkeypatch.setattr(_SELECTOR_LOOP, "sock_connect", _selector_sock_connect)
    monkeypatch.setattr(_PROACTOR_LOOP, "sock_connect", _proactor_sock_connect)
    monkeypatch.setattr(_PROACTOR_LOOP, "sock_sendto", _proactor_sock_sendto)
    monkeypatch.setattr(_PROACTOR_DATAGRAMS, "sendto", _proactor_datagram_sendto)
    if pg_generators is not None:
        marked = any("postgres" in mark.args for mark in request.node.iter_markers("integration"))
        monkeypatch.setattr(pg_generators, _HOOK, _guarded(marked))
