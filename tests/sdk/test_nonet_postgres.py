"""The network guard's one exception (tests/nonet.py): a test marked integration("postgres")
may reach the throwaway database that MESHLOOP_PG_DSN names, and nothing else. Every other
psycopg connection fails with NetworkBlocked before libpq opens a socket.

The guard hooks the step that every psycopg connection takes first, and which one that is
has changed within psycopg 3.3, so the guard finds it by trying, when it is imported, and
refuses to run without it. Tests below pin that search down, with stand-ins for psycopg.

Only the last test needs the database; the others run in the default, offline suite, so the
rule is checked there too.
"""

from __future__ import annotations

import types
from typing import Any

import pytest

try:
    import psycopg
    import psycopg.generators as pg_generators
    from psycopg.conninfo import make_conninfo
except ImportError:  # the postgres extra is not installed
    pytest.skip("needs psycopg: pip install 'meshloop[postgres]'", allow_module_level=True)

from tests import nonet
from tests.nonet import NetworkBlocked
from tests.throwaway_postgres import DSN, NO_DATABASE, SUPERUSER, superuser_password

POSTGRES = pytest.mark.integration("postgres")
LOOPBACK = "host=127.0.0.1 port=5432 dbname=runs"


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every connection that got past the guard to libpq. In the tests that take this, none
    may: libpq is replaced by a stand-in that records the attempt."""
    attempts: list[str] = []

    def libpq(conninfo: str, *args: Any, **kwargs: Any) -> None:
        attempts.append(conninfo)
        raise AssertionError("the guard let a connection through")

    monkeypatch.setattr(nonet, "_REAL_HOOK", libpq)
    return attempts


@pytest.mark.parametrize(
    "conninfo",
    [LOOPBACK, "host=192.0.2.1 port=5432 dbname=runs", "host=/tmp dbname=runs"],
    ids=["loopback", "another machine", "unix socket"],
)
def test_a_test_without_the_mark_opens_no_postgres_connection(conninfo, opened):
    with pytest.raises(NetworkBlocked, match=r"marked integration\('postgres'\)"):
        psycopg.connect(conninfo)
    assert opened == []


@pytest.mark.integration("redis")
def test_another_integration_mark_does_not_open_postgres(opened):
    with pytest.raises(NetworkBlocked, match=r"marked integration\('postgres'\)"):
        psycopg.connect(LOOPBACK)
    assert opened == []


@POSTGRES
@pytest.mark.asyncio
async def test_async_connections_are_guarded_too(monkeypatch, opened):
    monkeypatch.delenv("MESHLOOP_PG_DSN", raising=False)
    with pytest.raises(NetworkBlocked, match="MESHLOOP_PG_DSN is not set"):
        await psycopg.AsyncConnection.connect(LOOPBACK)
    assert opened == []


@POSTGRES
def test_a_variable_naming_another_machine_opens_nothing(monkeypatch, opened):
    monkeypatch.setenv("MESHLOOP_PG_DSN", "host=192.0.2.1 port=5432 user=u password=hunter2")
    for conninfo in "host=192.0.2.1 port=5432", LOOPBACK:
        with pytest.raises(NetworkBlocked, match="must name a database on this machine") as caught:
            psycopg.connect(conninfo)
        assert "hunter2" not in str(caught.value)
    assert opened == []


ANY_ADDRESS = ["host=0.0.0.0", "host=::", "hostaddr=0.0.0.0", "host=localhost hostaddr=::"]


@POSTGRES
@pytest.mark.parametrize("where", ANY_ADDRESS)
def test_the_any_address_is_not_the_database_on_this_machine(where, monkeypatch, opened):
    """A socket connect to the "any" address (0.0.0.0, ::) reaches this machine, so the
    socket guard allows it. The Postgres exception allows loopback only: neither the
    variable nor the connection may name the "any" address."""
    monkeypatch.setenv("MESHLOOP_PG_DSN", f"{where} port=5432 dbname=runs")
    with pytest.raises(NetworkBlocked, match="must name a database on this machine"):
        psycopg.connect(LOOPBACK)
    monkeypatch.setenv("MESHLOOP_PG_DSN", LOOPBACK)
    with pytest.raises(NetworkBlocked, match="not the loopback port"):
        psycopg.connect(f"{where} port=5432 dbname=runs")
    assert opened == []


SERVICES = [
    pytest.param({"conninfo": "service=probe"}, "names a service", id="service= alone"),
    pytest.param({"conninfo": LOOPBACK + " service=probe"}, "names a service", id="service="),
    pytest.param({"PGSERVICE": "probe"}, "PGSERVICE set", id="PGSERVICE"),
    pytest.param({"PGSERVICEFILE": "file"}, "PGSERVICEFILE set", id="PGSERVICEFILE"),
    pytest.param({"dsn": LOOPBACK + " service=probe"}, "names a service", id="in the DSN"),
]


@POSTGRES
@pytest.mark.parametrize(("how", "message"), SERVICES)
def test_a_service_file_cannot_send_a_marked_test_elsewhere(
    how, message, monkeypatch, tmp_path, opened
):
    """A libpq service file names a host and a port, and those beat the connection string's
    and PGHOST's and PGPORT's, the ones the guard reads. Here the variables name the
    allowed database and the file names another machine: the guard allows no service."""
    services = tmp_path / "pg_service.conf"
    services.write_text("[probe]\nhost=192.0.2.1\nport=5432\n")
    monkeypatch.setenv("MESHLOOP_PG_DSN", how.get("dsn", LOOPBACK))
    monkeypatch.setenv("PGHOST", "127.0.0.1")
    monkeypatch.setenv("PGPORT", "5432")
    for variable in "PGSERVICE", "PGSERVICEFILE":
        monkeypatch.delenv(variable, raising=False)
        if variable in how:
            value = str(services) if variable == "PGSERVICEFILE" else how[variable]
            monkeypatch.setenv(variable, value)
    with pytest.raises(NetworkBlocked, match=message):
        psycopg.connect(how.get("conninfo", LOOPBACK))
    assert opened == []
    monkeypatch.delenv("PGSERVICE", raising=False)
    monkeypatch.delenv("PGSERVICEFILE", raising=False)
    monkeypatch.setenv("MESHLOOP_PG_DSN", LOOPBACK)
    with pytest.raises(AssertionError, match="let a connection through"):
        psycopg.connect(LOOPBACK)  # without a service, the same connection is let through
    assert len(opened) == 1


# ---- The hook --------------------------------------------------------------------------------


def test_the_guard_found_the_step_this_psycopgs_connections_take():
    """The search the guard made at import, made again: a stand-in in the found hook's place
    hears from a connection opened with psycopg.connect and from one opened with
    psycopg.AsyncConnection.connect (and neither reaches libpq, which the stand-in stops
    first). In this test, the hook's place holds the guard itself."""
    assert nonet._HOOK in nonet._HOOKS
    assert nonet._find_hook(pg_generators, nonet._SELF_CHECKS) == nonet._HOOK
    assert getattr(pg_generators, nonet._HOOK) is not nonet._REAL_HOOK  # guarded right now


def a_psycopg(**hooks: Any) -> Any:
    """A stand-in for psycopg.generators with only these functions."""
    return types.SimpleNamespace(**hooks)


def nothing(*args: Any, **kwargs: Any) -> None:
    """A stand-in for one of psycopg.generators' functions."""


def a_connection_through(generators: Any, name: str) -> Any:
    """A stand-in for a connection that psycopg opens through generators.<name>."""

    def connect() -> None:
        getattr(generators, name)("host=127.0.0.1 port=1")
        raise AssertionError("libpq would connect now")

    return connect


def test_the_hook_of_an_older_psycopg_is_found_too():
    """psycopg 3.3.4 and 3.3.6 start a connection with generators.connect(), and have no
    connect_start(); 3.3.11 calls connect_start(), and keeps a connect() that no connection
    calls. The search puts back every function it stands in for."""
    older = a_psycopg(connect=nothing)
    assert nonet._find_hook(older, [a_connection_through(older, "connect")]) == "connect"
    assert older.connect is nothing
    newer = a_psycopg(connect_start=nothing, connect=nothing)
    checks = [a_connection_through(newer, "connect_start")] * 2
    assert nonet._find_hook(newer, checks) == "connect_start"
    assert newer.connect_start is nothing and newer.connect is nothing


def test_a_psycopg_whose_connections_skip_every_hook_fails_loudly():
    """A psycopg that has the functions but opens its connections some other way: guarding
    them would guard nothing, so the guard refuses to load, and the whole run fails."""
    other = a_psycopg(connect_start=nothing, connect=nothing)

    def connect_some_other_way() -> None:
        raise OSError("libpq connected without either")

    with pytest.raises(RuntimeError, match="does not go through") as caught:
        nonet._find_hook(other, [connect_some_other_way])
    assert "generators.connect_start() or generators.connect()" in str(caught.value)
    assert other.connect_start is nothing and other.connect is nothing


def test_a_hook_that_only_some_connections_take_is_not_enough():
    """Every check must reach the hook: here the sync connection does and the async one does
    not."""
    half = a_psycopg(connect_start=nothing)
    checks = [a_connection_through(half, "connect_start"), lambda: None]
    with pytest.raises(RuntimeError, match="does not go through"):
        nonet._find_hook(half, checks)


def test_a_psycopg_without_either_function_fails_loudly():
    with pytest.raises(RuntimeError, match="has neither"):
        nonet._find_hook(a_psycopg(), [lambda: None])


# ---- The database --------------------------------------------------------------------------


@POSTGRES
@pytest.mark.skipif(not DSN, reason=NO_DATABASE)
def test_a_marked_test_reaches_that_database_and_nothing_else():
    with superuser_password(), psycopg.connect(SUPERUSER) as conn:
        assert conn.execute("SELECT 1").fetchone() == (1,)
        port = conn.info.port
    elsewhere = [
        make_conninfo(SUPERUSER, port=str(port + 1)),  # another port on this machine
        make_conninfo(SUPERUSER, host="192.0.2.1"),  # another machine
        make_conninfo(SUPERUSER, hostaddr="192.0.2.1"),  # the same host name, another address
        make_conninfo(SUPERUSER, host="/tmp"),  # a unix socket
    ]
    for conninfo in elsewhere:
        with pytest.raises(NetworkBlocked) as caught:
            psycopg.connect(conninfo)
        assert conninfo not in str(caught.value)  # the guard never shows the string
