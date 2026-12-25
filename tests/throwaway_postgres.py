"""The throwaway Postgres that the PostgresJournal tests use: the one MESHLOOP_PG_DSN names.

Each test gets a corner of it of its own (``fresh_database``): a schema with the journal
installed, the role that owns its tables, and the application's login role, which every
journal of the test connects as. So every test runs the journal the way it is deployed: as a
role that is not a superuser and that row-level security applies to, with a key for each
tenant made by ``new_tenant_key()``. When the test ends, all of it is dropped, after every
session its roles still have is ended.

Without MESHLOOP_PG_DSN, a test that asks for a corner is skipped. The connection string is
never printed: it holds a password.

No connection string that a test makes holds a password either, because pytest prints the
arguments of every call in a failing test's traceback, and psycopg rebuilds the string it
was given inside ``connect()``. libpq reads the passwords from elsewhere: the DSN's from
PGPASSWORD, which is set while a corner exists (``superuser_password``), and the application
role's from a password file of the corner's own, which holds nothing else. The DSN's
password is never written to a file.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import secrets
import tempfile
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from meshloop.journal_postgres import install, new_tenant_key

DSN = os.environ.get("MESHLOOP_PG_DSN", "")
NO_DATABASE = "needs a throwaway Postgres: set MESHLOOP_PG_DSN (see tests/nonet.py)"


def _without_password(dsn: str) -> tuple[str, str | None]:
    """``dsn`` without its password, and the password (None when it has none)."""
    if not dsn:
        return "", None
    try:
        params: dict[str, Any] | None = conninfo_to_dict(dsn)
    except psycopg.Error:
        params = None  # raised below, outside this block: libpq's message quotes the string
    if params is None:
        raise RuntimeError("MESHLOOP_PG_DSN is not a connection string that libpq can read")
    password = params.pop("password", None)
    return make_conninfo("", **params), password


# The superuser's connection string, without the password: connect with it inside
# superuser_password() (a corner is inside it all along).
SUPERUSER, _PASSWORD = _without_password(DSN)


@contextlib.contextmanager
def superuser_password() -> Iterator[None]:
    """PGPASSWORD holds the DSN's password while the block runs, and what it held before
    after it."""
    if _PASSWORD is None:  # the DSN has none: libpq finds it elsewhere, or needs none
        yield
        return
    before = os.environ.get("PGPASSWORD")
    os.environ["PGPASSWORD"] = _PASSWORD
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("PGPASSWORD", None)
        else:
            os.environ["PGPASSWORD"] = before


def _write_passfile(path: str, role: str, password: str) -> None:
    """A libpq password file with one line: ``role``'s password, for any host, port and
    database. Made readable by its owner only, as libpq requires."""

    def escaped(value: str) -> str:
        return value.replace("\\", "\\\\").replace(":", "\\:")

    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as file:
        file.write(f"*:*:*:{escaped(role)}:{escaped(password)}\n")


@dataclass
class Database:
    """One test's corner of the throwaway database. Every name in it holds ``tag``, so two
    tests never share anything."""

    tag: str
    password: str = field(repr=False)  # the application role's
    passfile: str = ""  # the libpq password file that holds it
    schemas: list[str] = field(default_factory=list)  # every schema the test made
    roles: list[str] = field(default_factory=list)  # every role the test made
    keys: dict[tuple[str, str], str] = field(default_factory=dict, repr=False)  # by schema, tenant

    @property
    def schema(self) -> str:
        """The schema the journal is installed in."""
        return f"mlt_{self.tag}"

    @property
    def owner(self) -> str:
        """The role that owns the tables: install() runs as it."""
        return f"mlt_{self.tag}_owner"

    @property
    def app(self) -> str:
        """The application's role: a login of its own, with a password."""
        return f"mlt_{self.tag}_app"

    def as_app(self, **options: Any) -> str:
        """The application role's connection string. Its password stays in the passfile:
        ``password=''`` keeps PGPASSWORD (the superuser's) from applying, and so libpq reads
        the file. A ``password`` in ``options`` is used instead."""
        params = {"user": self.app, "password": "", "passfile": self.passfile, **options}
        return make_conninfo(SUPERUSER, **params)

    def as_superuser(self, **options: Any) -> str:
        """The DSN's own role (a superuser), without its password."""
        return make_conninfo(SUPERUSER, **options) if options else SUPERUSER

    def as_owner(self) -> str:
        """The owner cannot log in: the DSN's superuser connects and becomes it at once."""
        return self.as_superuser(options=f"-c role={self.owner}")

    async def admin(self) -> psycopg.AsyncConnection[Any]:
        """A superuser's connection, for what a test does behind the journal's back. Use it
        as ``async with await db.admin() as admin:``."""
        return await psycopg.AsyncConnection.connect(
            self.as_superuser(application_name=f"mlt_{self.tag}"), autocommit=True
        )

    def table(self, name: str) -> sql.Identifier:
        return sql.Identifier(self.schema, name)

    def another_schema(self, name: str) -> str:
        """A schema name that holds ``name``, dropped when the test ends."""
        schema = f"{name}_{self.tag}"
        self.schemas.append(schema)
        return schema

    def another_role(self, name: str) -> str:
        """A role name that holds ``name``, dropped when the test ends. The test makes it."""
        role = f"mlt_{self.tag}_{name}"
        self.roles.append(role)
        return role

    def key(self, tenant: str, schema: str | None = None) -> str:
        """The tenant's key in the schema (the journal's, unless told otherwise), made by
        new_tenant_key() as the owner on first use, as a ``Key``. It is called from inside
        the test's running event loop, so it runs the coroutine on a loop of its own, in a
        thread."""
        where = (schema or self.schema, tenant)
        if where not in self.keys:
            made = new_tenant_key(self.as_owner(), tenant, where[0])
            with ThreadPoolExecutor(1) as thread:
                self.keys[where] = Key(thread.submit(asyncio.run, made).result())
        return self.keys[where]


class Key(str):
    """A tenant's key that a repr does not show: pytest prints every argument of every
    frame of a failing test's traceback with repr(), and the journal's constructor takes a
    key. Everywhere else (a query's parameter, an f-string, ==) it is the key itself."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<a tenant key>"


@contextlib.asynccontextmanager
async def fresh_database() -> AsyncIterator[Database]:
    if not DSN:
        pytest.skip(NO_DATABASE)
    with superuser_password(), tempfile.TemporaryDirectory(prefix="mlt_") as folder:
        db = Database(tag=secrets.token_hex(4), password=secrets.token_hex(16))
        db.passfile = os.path.join(folder, "pgpass")
        _write_passfile(db.passfile, db.app, db.password)
        async with _corner(db):
            yield db


@contextlib.asynccontextmanager
async def _corner(db: Database) -> AsyncIterator[None]:
    """Makes the corner's roles and installs its journal, and drops all of it after. The
    dropping covers a corner whose making failed halfway too: whatever exists of it goes."""
    db.schemas.append(db.schema)
    db.roles += [db.owner, db.app]
    async with await db.admin() as admin:
        cur = await admin.execute(
            "SELECT rolsuper, current_database() FROM pg_roles WHERE rolname = current_user"
        )
        row = await cur.fetchone()
        assert row is not None
        if not row[0]:
            pytest.skip("MESHLOOP_PG_DSN must name a superuser: the tests make their own roles")
    database = sql.Identifier(row[1])
    try:
        async with await db.admin() as admin:
            owner, app = sql.Identifier(db.owner), sql.Identifier(db.app)
            await admin.execute(sql.SQL("CREATE ROLE {} NOLOGIN").format(owner))
            await admin.execute(
                sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(app, sql.Literal(db.password))
            )
            await _on_the_database(
                admin, sql.SQL("GRANT CREATE ON DATABASE {} TO {}").format(database, owner)
            )
        await install(db.as_owner(), db.schema, grant_to=db.app)
        yield
    finally:
        async with await db.admin() as admin:
            await admin.execute("SET lock_timeout = '20s'")
            await admin.execute(
                "SELECT pg_terminate_backend(pid, 5000) FROM pg_stat_activity"
                " WHERE pid <> pg_backend_pid() AND (usename = %s OR application_name = %s)",
                (db.app, f"mlt_{db.tag}"),
            )
            for schema in db.schemas:
                await admin.execute(
                    sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema))
                )
            cur = await admin.execute(
                "SELECT rolname FROM pg_roles WHERE rolname = ANY(%s)", (db.roles,)
            )
            found = [row[0] for row in await cur.fetchall()]
            if found:
                roles = sql.SQL(", ").join(sql.Identifier(role) for role in found)
                # DROP OWNED also takes back what was granted to the roles (CREATE on the
                # database).
                await _on_the_database(admin, sql.SQL("DROP OWNED BY {}").format(roles))
                await admin.execute(sql.SQL("DROP ROLE {}").format(roles))


async def _on_the_database(admin: psycopg.AsyncConnection[Any], statement: sql.Composed) -> None:
    """Runs a statement that changes the database's own row in pg_database (a grant on the
    database, or DROP OWNED taking one back). Two corners doing so at once, as when test
    runs share the database, can fail with "tuple concurrently updated": then it is tried
    again, a few times."""
    for attempt in range(20):
        try:
            await admin.execute(statement)
            return
        except psycopg.errors.InternalError_ as exc:
            if "tuple concurrently updated" not in str(exc) or attempt == 19:
                raise
        await asyncio.sleep(0.02 * (attempt + 1))
