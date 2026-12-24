"""The network guard (tests/nonet.py) blocks other machines and leaves this one reachable."""

import socket

import pytest

from tests.nonet import NetworkBlocked


def test_reaching_another_machine_fails_at_once():
    """A connect or a name lookup for another machine raises NetworkBlocked, before any packet is sent. 192.0.2.1 is TEST-NET-1, an address reserved for examples."""
    with socket.socket() as sock, pytest.raises(NetworkBlocked):
        sock.connect(("192.0.2.1", 80))
    with pytest.raises(NetworkBlocked):
        socket.getaddrinfo("example.com", 443)


def test_this_machine_stays_reachable():
    """Loopback stays open: asyncio uses it itself, and some tests run a server on it."""
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        with socket.create_connection(server.getsockname(), timeout=1):
            pass
