"""Keep a test suite off the network.

Tests talk to fakes (``FakeLLM``, ``httpx.MockTransport``). This fixture makes that a rule: a
test that tries to reach another machine fails at once, instead of passing or hanging depending
on the network it happens to run on. Loopback stays open, because asyncio uses it itself (on
Windows its wake-up pipe is a pair of loopback sockets).

The error is a ``RuntimeError`` on purpose, not an ``OSError``: code under test handles
connection errors gracefully (the provider turns them into an ``error`` stop), so an ``OSError``
could make an accidental network call look like a passing test.
"""

from __future__ import annotations

import ipaddress
import socket
from typing import Any

import pytest

_REAL_CONNECT = socket.socket.connect
_REAL_CONNECT_EX = socket.socket.connect_ex
_REAL_GETADDRINFO = socket.getaddrinfo


class NetworkBlocked(RuntimeError):
    """A test tried to reach another machine."""


def _is_local_host(host: Any) -> bool:
    if host is None:  # getaddrinfo(None, port) means this machine
        return True
    if isinstance(host, bytes):
        host = host.decode()
    host = str(host).strip("[]").split("%", 1)[0]  # "[::1]", "fe80::1%en0"
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _check(sock: socket.socket, address: Any) -> None:
    if sock.family == getattr(socket, "AF_UNIX", None):
        return
    host = address[0] if isinstance(address, tuple) else address
    if not _is_local_host(host):
        raise NetworkBlocked(f"tests must not use the network: connect to {address!r}")


def _connect(self: socket.socket, address: Any) -> None:
    _check(self, address)
    _REAL_CONNECT(self, address)


def _connect_ex(self: socket.socket, address: Any) -> int:
    _check(self, address)
    return _REAL_CONNECT_EX(self, address)


def _getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
    if not _is_local_host(host):
        raise NetworkBlocked(f"tests must not use the network: name lookup for {host!r}")
    return _REAL_GETADDRINFO(host, *args, **kwargs)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(socket.socket, "connect", _connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", _getaddrinfo)
