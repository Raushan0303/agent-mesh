"""The network guard (tests/nonet.py) blocks other machines and leaves this one reachable.

Each way out has its own case, so each platform's test job proves the guard on that platform:
on Windows, asyncio's default loop connects and sends without socket.connect or sendto.
192.0.2.1 is TEST-NET-1, an address reserved for examples, so a packet the guard let out by
mistake would reach no one. The async tests are marked one by one: a module-wide mark would
warn on the others."""

import asyncio
import socket
import types
from asyncio import proactor_events

import pytest

import tests.nonet as nonet
from tests.nonet import NetworkBlocked, _is_local_host

ANOTHER_MACHINE = ("192.0.2.1", 80)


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


def test_connect_ex_to_another_machine_fails_at_once():
    with socket.socket() as sock:
        sock.settimeout(1)  # a guard that let it through would fail the test, not hang it
        with pytest.raises(NetworkBlocked):
            sock.connect_ex(ANOTHER_MACHINE)


@pytest.mark.parametrize(
    "flags", [(), (0,)], ids=["sendto(data, address)", "sendto(data, flags, address)"]
)
def test_a_datagram_to_another_machine_fails_at_once(flags):
    """UDP needs no connect: each datagram names its address as it is sent (a StatsD client,
    a DNS query)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock, pytest.raises(NetworkBlocked):
        sock.sendto(b"hello", *flags, ANOTHER_MACHINE)


@pytest.mark.skipif(not hasattr(socket.socket, "sendmsg"), reason="Windows has no sendmsg")
def test_sendmsg_to_another_machine_fails_at_once():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock, pytest.raises(NetworkBlocked):
        sock.sendmsg([b"hello"], [], 0, ANOTHER_MACHINE)


def test_a_datagram_to_this_machine_is_delivered():
    with (
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender,
    ):
        receiver.bind(("127.0.0.1", 0))
        receiver.settimeout(1)
        sender.sendto(b"one", receiver.getsockname())
        sender.sendto(b"two", 0, receiver.getsockname())
        expected = [b"one", b"two"]
        if hasattr(socket.socket, "sendmsg"):
            sender.sendmsg([b"three"], [], 0, receiver.getsockname())
            expected.append(b"three")
        assert [receiver.recv(16) for _ in expected] == expected


LOOKUPS = {
    "getaddrinfo": lambda: socket.getaddrinfo("example.com", 443),
    "gethostbyname": lambda: socket.gethostbyname("example.com"),
    "gethostbyname_ex": lambda: socket.gethostbyname_ex("example.com"),
    "gethostbyaddr": lambda: socket.gethostbyaddr("192.0.2.1"),
    "getnameinfo": lambda: socket.getnameinfo(ANOTHER_MACHINE, 0),
    "gethostbyaddr of the any address": lambda: socket.gethostbyaddr("0.0.0.0"),
    "getnameinfo of the any address": lambda: socket.getnameinfo(("0.0.0.0", 80), 0),
    "getaddrinfo of an address with a final dot": lambda: socket.getaddrinfo("127.0.0.1.", 80),
}


@pytest.mark.parametrize("lookup", LOOKUPS.values(), ids=LOOKUPS.keys())
def test_a_name_lookup_for_another_machine_fails_at_once(lookup):
    """Each of these asks a DNS server, which is another machine. A reverse lookup of the
    "any" address can ask one too, though a connect to that address stays on this machine,
    and so can a lookup of "127.0.0.1.": with a final dot it is a name, not an address."""
    with pytest.raises(NetworkBlocked):
        lookup()


def test_a_name_lookup_for_this_machine_still_answers():
    """Lookups of this machine's numeric address need no DNS server."""
    assert socket.gethostbyname("127.0.0.1") == "127.0.0.1"
    numeric = socket.NI_NUMERICHOST | socket.NI_NUMERICSERV
    assert socket.getnameinfo(("127.0.0.1", 80), numeric) == ("127.0.0.1", "80")


@pytest.mark.asyncio
async def test_an_asyncio_connect_to_another_machine_fails_at_once():
    """On this platform's default loop (on Windows the proactor, which never calls
    socket.connect): the way httpx connects to an IP address, with no name lookup first, a
    UDP endpoint, and sock_connect itself. The timeout makes a guard that let one through
    fail the test, not hang it."""
    loop = asyncio.get_running_loop()
    with pytest.raises(NetworkBlocked):
        await asyncio.wait_for(loop.create_connection(asyncio.Protocol, *ANOTHER_MACHINE), 2)
    endpoint = loop.create_datagram_endpoint(asyncio.DatagramProtocol, remote_addr=ANOTHER_MACHINE)
    with pytest.raises(NetworkBlocked):
        await asyncio.wait_for(endpoint, 2)
    with socket.socket() as sock:
        sock.setblocking(False)
        with pytest.raises(NetworkBlocked):
            await asyncio.wait_for(loop.sock_connect(sock, ANOTHER_MACHINE), 2)


@pytest.mark.asyncio
async def test_an_asyncio_connect_to_this_machine_works():
    server = await asyncio.start_server(lambda reader, writer: writer.close(), "127.0.0.1", 0)
    async with server:
        host, port = server.sockets[0].getsockname()[:2]
        _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), 2)
        writer.close()
        await writer.wait_closed()


class RecordingIOCP:
    """Stands in for IOCP, the Windows API the proactor loop connects and sends through,
    and records each address that reached it."""

    def __init__(self):
        self.reached = []

    async def connect(self, sock, address):
        self.reached.append(address)

    async def sendto(self, sock, data, flags=0, addr=None):
        self.reached.append(addr)


@pytest.mark.asyncio
async def test_the_proactor_loop_checks_each_address_before_the_operating_system_sees_it():
    """Windows' default loop connects and sends through IOCP, so the guard checks inside its
    methods. They run here on every platform, over a stand-in for IOCP: another machine's
    address never reaches it, this machine's does."""
    iocp = RecordingIOCP()
    loop = types.SimpleNamespace(_debug=False, _proactor=iocp)
    proactor_loop = proactor_events.BaseProactorEventLoop
    with socket.socket() as tcp, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        with pytest.raises(NetworkBlocked):
            await proactor_loop.sock_connect(loop, tcp, ANOTHER_MACHINE)
        with pytest.raises(NetworkBlocked):
            await proactor_loop.sock_sendto(loop, udp, b"hello", ANOTHER_MACHINE)
        await proactor_loop.sock_connect(loop, tcp, ("127.0.0.1", 80))
        await proactor_loop.sock_sendto(loop, udp, b"hello", ("127.0.0.1", 81))
    assert iocp.reached == [("127.0.0.1", 80), ("127.0.0.1", 81)]


def test_the_proactor_datagram_transport_checks_each_address(monkeypatch):
    """A UDP endpoint on the proactor loop hands each datagram to IOCP itself. Here the real
    send is a recorder."""
    sent = []
    monkeypatch.setattr(
        nonet, "_REAL_PROACTOR_DATAGRAM_SENDTO", lambda transport, data, addr: sent.append(addr)
    )
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        transport = types.SimpleNamespace(_sock=udp)
        with pytest.raises(NetworkBlocked):
            proactor_events._ProactorDatagramTransport.sendto(transport, b"hello", ANOTHER_MACHINE)
        proactor_events._ProactorDatagramTransport.sendto(transport, b"hello", ("127.0.0.1", 80))
        proactor_events._ProactorDatagramTransport.sendto(
            transport, b"hello"
        )  # to the address it connected to
    assert sent == [("127.0.0.1", 80), None]


THIS_MACHINE = [
    "localhost",
    "LOCALHOST",
    "localhost.",
    "api.localhost",
    b"localhost",
    "127.0.0.1",
    "127.1.2.3",
    "::1",
    "[::1]",
    "::1%lo0",
    "::ffff:127.0.0.1",
    None,
    "",
    "0.0.0.0",
    "::",
]
ANOTHER_MACHINES = [
    "example.com",
    "localhost.example.com",
    "notlocalhost",
    ".",
    "localhost..",
    "192.0.2.1",
    "::ffff:192.0.2.1",
    "fe80::1%en0",
    "<broadcast>",
    "127.0.0.1.",
    "0.0.0.0.",
    "::1.",
]


@pytest.mark.parametrize("host", THIS_MACHINE)
def test_every_spelling_of_this_machine_is_let_through(host):
    """Names are not case sensitive, and "localhost." is "localhost" written as an absolute
    name. The "any" address (0.0.0.0, ::, or "") means this machine to a connect or a send."""
    assert _is_local_host(host)


@pytest.mark.parametrize("host", ANOTHER_MACHINES)
def test_other_machines_are_not_mistaken_for_this_one(host):
    """The final dot belongs to names only. "127.0.0.1." is no address: a resolver reads it
    as a name and asks a DNS server about it, so it is no spelling of loopback."""
    assert not _is_local_host(host)


@pytest.mark.parametrize("host", ["", "0.0.0.0", "::"])
def test_a_lookup_by_address_lets_only_loopback_through(host):
    """A reverse lookup of the "any" address can ask a DNS server; one of loopback cannot."""
    assert not _is_local_host(host, any_address=False)
    assert _is_local_host("127.0.0.1", any_address=False)
