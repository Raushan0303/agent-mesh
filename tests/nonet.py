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
"""

from __future__ import annotations

import ipaddress
import socket
from asyncio import proactor_events, selector_events
from typing import Any

import pytest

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


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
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
