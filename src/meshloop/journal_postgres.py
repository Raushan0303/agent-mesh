"""Every run's log in Postgres, shared by every worker that can reach the database.

``PostgresJournal`` keeps the promises of ``journal.py`` the way ``JsonlJournal`` does:

* appending the event already stored at ``seq`` changes nothing (a retried write); a
  different event there, a ``seq`` below 0 and one past the end (a gap) raise ``LogError``;
  a first ``run_started`` must name the run it is written to;
* an append is durable when it returns: it is one transaction, and Postgres has written
  its commit to disk before ``COMMIT`` returns;
* ``load`` only reads, in a read-only transaction, and refuses a record it cannot read
  exactly (``events.load_record``).

What it adds, for Distribution OS (one run per Instagram post, many clients, many workers):

* **Exact text.** A record is kept as the very JSON text ``dump_record`` made, in a
  ``text`` column. Never ``jsonb``: jsonb reorders keys, drops duplicate ones and refuses
  ``\\u0000``, and a log must read back exactly as it was written.
* **Leases on the database's clock.** ``lease(run_id)`` takes a run whose lease is free
  (never taken, released, or expired by the database's ``now()``) and gives the new holder
  the run's next **epoch**. The lease is renewed in the background while the block runs,
  on a connection kept for renewals while the journal holds a lease; a renewal never waits
  for a row that another transaction holds locked. Every append checks, inside its own
  transaction, that this journal still holds the run at its epoch, and keeps the lease row
  locked until it commits. A holder that was paused past its lease (a long GC pause, a
  suspended laptop) and wakes up after another worker took the run gets ``FencedError``,
  and nothing is written.
* **Clients kept apart.** Every row carries a tenant. Row-level security lets a transaction
  see and add only the rows of the tenant it proves it acts for: it names the tenant in the
  setting ``meshloop.tenant`` and shows that tenant's key in ``meshloop.tenant_key``. The
  keys come from ``new_tenant_key()``, and the database keeps only their SHA-256. The
  journal sets both for each of its transactions alone. A transaction that names a tenant
  without its key reaches none of the tables; one that names no tenant reaches only the
  runs of journals without a tenant. So no query, not even SQL typed by hand as the
  application's role, reaches a client's runs without that client's key. A journal
  refuses to work on a schema whose row-level security is not exactly what ``install()``
  made, or where its own role may reach more than ``install(grant_to=...)`` gives it.

Every error from the database is raised as ``StorageError``, with the psycopg error as its
``__cause__``: retrying is safe. Every other ``LogError`` comes from the journal's own
checks.

The tables are made by ``install()``, once, by the role that owns them. Design notes and
the options considered: ``adr/0008-postgres-journal.md``.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import math
import os
import secrets
import socket
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal, LiteralString, Self

# The ignores are for mypy where psycopg is not installed (CI's lint job installs the core
# dependencies only); where it is installed, "unused-ignore" keeps them quiet.
try:
    import psycopg  # type: ignore[import-not-found, unused-ignore]
    from psycopg import sql  # type: ignore[import-not-found, unused-ignore]
    from psycopg.conninfo import conninfo_to_dict  # type: ignore[import-not-found, unused-ignore]
    from psycopg.rows import TupleRow  # type: ignore[import-not-found, unused-ignore]
except ImportError as missing:  # the optional extra is not installed
    raise ImportError(
        "meshloop.journal_postgres needs psycopg 3: pip install 'meshloop[postgres]'"
    ) from missing

from pydantic_core import PydanticSerializationError

from .errors import (
    ConfigError,
    FencedError,
    LogError,
    MeshloopError,
    RunBusyError,
    StorageError,
)
from .events import SCHEMA_VERSION, Event, Record, RunStarted, dump_record, load_record
from .journal import _busy, _check_limit, _open_runs

logger = logging.getLogger(__name__)

# ---- The tables ---------------------------------------------------------------------------

# One tuple of statements per layout version: _MIGRATIONS[n - 1] turns layout n - 1 into
# layout n (layout 0 is a schema without the journal). install() runs the missing steps and
# records the new version in one transaction, so a failed install changes nothing: in
# Postgres, CREATE and ALTER are transactional. The layout version is about the tables;
# Record.v is about each record, and the two change independently. Row-level security is
# not a step here: install() puts it in place every time it runs (_secure below).
#
# {schema} is filled in by psycopg.sql as a quoted identifier, never by string formatting.
_MIGRATIONS: tuple[tuple[LiteralString, ...], ...] = (
    (
        """CREATE TABLE {schema}.layout (
            id integer PRIMARY KEY CHECK (id = 1),
            version integer NOT NULL
        )""",
        # One row per record. "record" is the record's JSON text exactly as dump_record
        # wrote it, the source of truth. The primary key keeps each run's records in seq
        # order and refuses a second row at a taken seq. written_at is when the database
        # stored the row, on its own clock: for people, never read by the journal.
        """CREATE TABLE {schema}.records (
            tenant text NOT NULL,
            run_id text NOT NULL,
            seq bigint NOT NULL CHECK (seq >= 0),
            record text NOT NULL,
            written_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (tenant, run_id, seq)
        )""",
        # One row per run that was ever leased, or written without a lease. A row is never
        # deleted: a release keeps the epoch, so the next holder's is higher and epochs never
        # repeat. holder is NULL while nobody holds the lease. Epoch 0 means never taken: an
        # append without a lease makes that row, so that it has a row to lock (_fence).
        """CREATE TABLE {schema}.leases (
            tenant text NOT NULL,
            run_id text NOT NULL,
            epoch bigint NOT NULL CHECK (epoch >= 0),
            holder text,
            expires_at timestamptz NOT NULL,
            PRIMARY KEY (tenant, run_id)
        )""",
        # One row per client: the SHA-256 of its key, never the key itself. Only the owner
        # can read or change it; tenant() below reads it for everyone else.
        """CREATE TABLE {schema}.tenant_keys (
            tenant text PRIMARY KEY,
            key_sha256 bytea NOT NULL
        )""",
    ),
)
LAYOUT = len(_MIGRATIONS)  # the layout this meshloop installs, reads and writes

# The tables of the layout, column by column: (name, type, NOT NULL, collation). install()
# refuses tables of these names that look different (a hand-made look-alike, a column someone
# changed), and a journal refuses to work on them. A text column has the database's default
# collation, as install() makes it ("default"; None for a type without collations). Another
# collation changes which texts the primary keys and the policies' "tenant = ..." take for
# equal: under a case-insensitive one, client 'ACME' would read acme's runs.
_COLUMNS: dict[str, tuple[tuple[str, str, bool, str | None], ...]] = {
    "layout": (("id", "integer", True, None), ("version", "integer", True, None)),
    "records": (
        ("tenant", "text", True, "default"),
        ("run_id", "text", True, "default"),
        ("seq", "bigint", True, None),
        ("record", "text", True, "default"),
        ("written_at", "timestamp with time zone", True, None),
    ),
    "leases": (
        ("tenant", "text", True, "default"),
        ("run_id", "text", True, "default"),
        ("epoch", "bigint", True, None),
        ("holder", "text", False, "default"),
        ("expires_at", "timestamp with time zone", True, None),
    ),
    "tenant_keys": (("tenant", "text", True, "default"), ("key_sha256", "bytea", True, None)),
}

# ---- Row-level security ---------------------------------------------------------------------

# The tenant a transaction acts for: every policy compares each row's tenant with it. The
# transaction names the tenant in the setting meshloop.tenant and proves it with the
# tenant's key in meshloop.tenant_key. Only the owner can read tenant_keys, so the function
# runs as its owner (SECURITY DEFINER).
#
# So nothing it runs may come from anyone else. Its search_path is pg_catalog, then pg_temp,
# where Postgres never looks for a function (and which, listed last, puts no temporary table
# first), and its body names every function and table in full, schema and all. On a search
# path that held the journal's schema, a role allowed to create objects there could make,
# say, a convert_to(text, text): Postgres prefers it to pg_catalog's convert_to(text, name)
# for the untyped 'UTF8', and so ran it as the owner, inside this very check. (A schema in
# which such a role may create objects is refused all the same: see install().)
#
# Naming no tenant needs no key: that is '', the runs of journals without a tenant. A wrong
# key, or a tenant that has none, is an error, never an empty answer, so a journal with a
# wrong key fails loudly instead of finding no runs. The message is the same whether the
# tenant exists or not, so it tells a guesser nothing.
#
# The body is sent as a string literal, not between $$, which a schema name may hold. A
# journal compares the body the catalog keeps with this text, exactly.
_TENANT_FUNCTION: LiteralString = (
    "CREATE OR REPLACE FUNCTION {schema}.tenant() RETURNS pg_catalog.text"
    " LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp"
    " AS {body}"
)
_TENANT_BODY: LiteralString = """
    DECLARE
        named text := coalesce(pg_catalog.current_setting('meshloop.tenant', true), '');
        given text := coalesce(pg_catalog.current_setting('meshloop.tenant_key', true), '');
    BEGIN
        IF named = '' OR EXISTS (
            SELECT 1 FROM {schema}.tenant_keys
            WHERE tenant = named
            AND key_sha256 = pg_catalog.sha256(pg_catalog.convert_to(given, 'UTF8'))
        ) THEN
            RETURN named;
        END IF;
        RAISE EXCEPTION USING ERRCODE = 'insufficient_privilege',
            MESSAGE = 'meshloop.tenant names a tenant, and meshloop.tenant_key is not its key';
    END
"""
# The function's search_path, as the catalog keeps it.
_TENANT_SEARCH_PATH = "search_path=pg_catalog, pg_temp"

# The policies, by table and name. "(SELECT tenant())" runs the function once per statement,
# not once per row. Records have no UPDATE or DELETE policy, so no record can be changed even
# by a role allowed to run those statements.
_POLICIES: dict[tuple[str, str], LiteralString] = {
    ("records", "read_own_runs"): "CREATE POLICY read_own_runs ON {schema}.records FOR SELECT"
    " USING (tenant = (SELECT {schema}.tenant()))",
    ("records", "add_to_own_runs"): "CREATE POLICY add_to_own_runs ON {schema}.records"
    " FOR INSERT WITH CHECK (tenant = (SELECT {schema}.tenant()))",
    ("leases", "own_leases"): "CREATE POLICY own_leases ON {schema}.leases"
    " USING (tenant = (SELECT {schema}.tenant()))"
    " WITH CHECK (tenant = (SELECT {schema}.tenant()))",
}


def _policies_made(tenant: str) -> dict[tuple[str, str], tuple[object, ...]]:
    """Each policy that install() makes, as _POLICIES_NOW reads it back: its command ('r' for
    SELECT, 'a' for INSERT, '*' for all of them), PERMISSIVE, for every role (PUBLIC), and its
    USING and WITH CHECK expressions as Postgres prints them. ``tenant`` is the function, as
    the catalog names it (``mlt_x.tenant()``)."""
    own = f"(tenant = ( SELECT {tenant} AS tenant))"
    return {
        ("records", "read_own_runs"): ("r", True, True, own, None),
        ("records", "add_to_own_runs"): ("a", True, True, None, own),
        ("leases", "own_leases"): ("*", True, True, own, own),
    }


# What install(grant_to=...) gives the application's role, and no more. Everything it held on
# the journal's schema and tables is taken back first, so these are exactly its rights there.
# * USAGE on the schema, never CREATE: a role that may create objects there could make some
#   that stand in for the journal's.
# * No UPDATE or DELETE on records: the log is append-only.
# * UPDATE on the leases table only for the three columns a lease changes. UPDATE on the
#   table as a whole would also let the role lock the whole table (LOCK TABLE ... IN ACCESS
#   EXCLUSIVE MODE) and stall every client; a column grant allows the statements, not that
#   lock. (The fence's FOR SHARE needs UPDATE on at least one column.)
# * Nothing on tenant_keys: the role cannot read the keys' hashes or add a key of its own.
_GRANTS: tuple[LiteralString, ...] = (
    "REVOKE ALL ON SCHEMA {schema} FROM {role}",
    "GRANT USAGE ON SCHEMA {schema} TO {role}",
    "REVOKE ALL ON {schema}.layout, {schema}.records, {schema}.leases, {schema}.tenant_keys"
    " FROM {role}",
    "GRANT SELECT ON {schema}.layout TO {role}",
    "GRANT SELECT, INSERT ON {schema}.records TO {role}",
    "GRANT SELECT, INSERT ON {schema}.leases TO {role}",
    "GRANT UPDATE (epoch, holder, expires_at) ON {schema}.leases TO {role}",
    "GRANT EXECUTE ON FUNCTION {schema}.tenant() TO {role}",
)
# And PUBLIC, every role, gets nothing on the tables or tenant(): install() takes back all
# that the tables' owner granted to it, even through a default privilege
# (ALTER DEFAULT PRIVILEGES ... TO PUBLIC), which grants it as the tables are made.
_TAKE_FROM_PUBLIC: tuple[LiteralString, ...] = (
    "REVOKE ALL ON {schema}.layout, {schema}.records, {schema}.leases, {schema}.tenant_keys"
    " FROM PUBLIC",
    "REVOKE ALL ON FUNCTION {schema}.tenant() FROM PUBLIC",
)
_LEASE_COLUMNS = ("epoch", "holder", "expires_at")  # what a lease changes
# The same, as what the application's role may then do: (object, column, privilege), where an
# object is "schema", a table, or "tenant()", and a column of None is the object as a whole.
_NEEDS: frozenset[tuple[str, str | None, str]] = frozenset(
    [("schema", None, "USAGE"), ("tenant()", None, "EXECUTE")]
    + [
        (table, column, privilege)
        for table, privileges in (
            ("layout", ("SELECT",)),
            ("records", ("SELECT", "INSERT")),
            ("leases", ("SELECT", "INSERT")),
        )
        for column, *_ in _COLUMNS[table]
        for privilege in privileges
    ]
    + [("leases", column, "UPDATE") for column in _LEASE_COLUMNS]
)

# What the catalog says about the schema, for the checks above. Each runs in a transaction
# whose search_path is pg_catalog's alone (_SETTINGS, _INSTALL_SETTINGS), so every name here
# is pg_catalog's, and an expression read back names the journal's function with its schema.
# A column's collation reads back as its oid, which _COLLATIONS names for the two that
# _COLUMNS holds: a cast to its name would cost every new connection's checks a few more
# lookups in the catalog.
_COLUMNS_NOW: LiteralString = (
    "SELECT c.relname, a.attname, format_type(a.atttypid, a.atttypmod), a.attnotnull,"
    " a.attcollation"
    " FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid"
    " JOIN pg_namespace n ON n.oid = c.relnamespace"
    " WHERE n.nspname = %s AND c.relkind = 'r' AND a.attnum > 0 AND NOT a.attisdropped"
    " ORDER BY c.relname, a.attnum"
)
# None for a type without collations (oid 0), and "default" for the database's own (oid 100,
# DEFAULT_COLLATION_OID, the same in every Postgres since 9.1). Any other is no column
# install() makes.
_COLLATIONS: dict[int, str | None] = {0: None, 100: "default"}
_TABLES_NOW: LiteralString = (
    "SELECT c.relname, c.relrowsecurity, c.relforcerowsecurity, c.relowner FROM pg_class c"
    " JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = %s AND c.relkind = 'r'"
    " AND c.relname IN ('layout', 'records', 'leases', 'tenant_keys')"
)
_POLICIES_NOW: LiteralString = (
    "SELECT c.relname, p.polname, p.polcmd, p.polpermissive, p.polroles = '{0}',"
    " pg_get_expr(p.polqual, p.polrelid), pg_get_expr(p.polwithcheck, p.polrelid)"
    " FROM pg_policy p JOIN pg_class c ON c.oid = p.polrelid"
    " JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = %s"
    " AND c.relname IN ('layout', 'records', 'leases', 'tenant_keys')"
)
_TENANT_NOW: LiteralString = (
    "SELECT p.oid::regprocedure::text, p.prosrc, l.lanname, p.prosecdef, p.provolatile,"
    " p.proconfig, p.prorettype = 'text'::regtype, p.proretset, p.proowner FROM pg_proc p"
    " JOIN pg_namespace n ON n.oid = p.pronamespace JOIN pg_language l ON l.oid = p.prolang"
    " WHERE n.nspname = %s AND p.proname = 'tenant' AND p.pronargs = 0"
)
_HAS_LAYOUT: LiteralString = (
    "SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace"
    " WHERE n.nspname = %s AND c.relname = 'layout' AND c.relkind = 'r'"
)
# Who owns the tables and tenant(): one role, unless someone gave one of them away.
_OWNERS_NOW: LiteralString = (
    "SELECT DISTINCT pg_get_userbyid(o.owner)::text FROM (SELECT c.relowner FROM pg_class c"
    " JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = %s AND c.relkind = 'r'"
    " AND c.relname IN ('layout', 'records', 'leases', 'tenant_keys')"
    " UNION ALL SELECT p.proowner FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace"
    " WHERE n.nspname = %s AND p.proname = 'tenant' AND p.pronargs = 0) o(owner) ORDER BY 1"
)
# Whether every role (PUBLIC, as 'public') may create objects in the schema.
_MAY_CREATE: LiteralString = (
    "SELECT has_schema_privilege(%s, n.oid, 'CREATE') FROM pg_namespace n WHERE n.nspname = %s"
)
# What install() grants and takes back, as the catalog keeps it: every privilege that a role
# (none when NULL) holds on the schema itself, and that it or PUBLIC holds on the tables,
# their columns and tenant(), whoever granted it, as (object, column, grantee: NULL for
# PUBLIC, privilege, with grant option). An object nobody granted anything on has its default
# privileges (acldefault): a function's give EXECUTE to PUBLIC.
_GRANTED_NOW: LiteralString = (
    "WITH n AS (SELECT oid, nspacl, nspowner FROM pg_namespace WHERE nspname = %s),"
    " whom AS (SELECT 0::oid AS oid UNION ALL SELECT oid FROM pg_roles WHERE rolname = %s),"
    " t AS (SELECT c.oid, c.relname, c.relacl, c.relowner FROM pg_class c, n"
    " WHERE c.relnamespace = n.oid AND c.relkind = 'r'"
    " AND c.relname IN ('layout', 'records', 'leases', 'tenant_keys')),"
    " acl(object, col, items) AS ("
    "SELECT 'schema', NULL, coalesce(nspacl, acldefault('n', nspowner)) FROM n"
    " UNION ALL SELECT t.relname::text, NULL, coalesce(t.relacl, acldefault('r', t.relowner))"
    " FROM t UNION ALL SELECT t.relname::text, a.attname::text, a.attacl FROM t"
    " JOIN pg_attribute a ON a.attrelid = t.oid AND a.attnum > 0 AND NOT a.attisdropped"
    " AND a.attacl IS NOT NULL"
    " UNION ALL SELECT 'tenant()', NULL, coalesce(p.proacl, acldefault('f', p.proowner))"
    " FROM pg_proc p, n WHERE p.pronamespace = n.oid AND p.proname = 'tenant' AND p.pronargs = 0)"
    " SELECT DISTINCT acl.object, acl.col, r.rolname::text, e.privilege_type, e.is_grantable"
    " FROM acl CROSS JOIN LATERAL aclexplode(acl.items) e LEFT JOIN pg_roles r ON r.oid = e.grantee"
    " WHERE e.grantee IN (SELECT oid FROM whom) AND (acl.object <> 'schema' OR e.grantee <> 0)"
)

# ---- What a role may reach ----------------------------------------------------------------
# A role may use what is granted to it, to PUBLIC, and to each role it belongs to and inherits
# from (has_*_privilege() counts all three). It may also become, with SET ROLE, a role it
# belongs to without inheriting from it (NOINHERIT, or GRANT ... WITH INHERIT FALSE), and
# with ADMIN alone it may grant itself that. pg_has_role(..., 'MEMBER') counts every one of
# these ways: each such role is one the journal's role may act as.
#
# Whatever any of them is granted, these reach every client's runs, change the journal's
# objects, or can make themselves able to: a superuser; a role not held to row-level security
# (BYPASSRLS); one allowed to read every row through replication (REPLICATION); the owner of
# the schema (it may grant itself CREATE there again at any time, and drop any object in it),
# of a table, or of tenant(); before Postgres 16, a role with CREATEROLE, which could grant
# itself any role but a superuser, the tables' owner among them; and the predefined roles
# that read or write the server's files or run programs on it (_SERVER_ROLES below), which
# Postgres's documentation says can be used to gain superuser-level access. With
# pg_execute_server_program, a role with no key read every client's records straight out of
# the records table's data file (COPY ... FROM PROGRAM).
#
# The roles the role (the session's login role when NULL) may act as, itself first: name,
# itself, superuser, BYPASSRLS, REPLICATION, CREATEROLE, owns the schema, the tables it owns,
# owns tenant(). For a superuser, itself alone: it may act as every role.
_ACTING: LiteralString = (
    "SELECT r.rolname::text, r.oid = me.oid, r.rolsuper, r.rolbypassrls, r.rolreplication,"
    " r.rolcreaterole, r.oid = n.nspowner, ARRAY(SELECT c.relname::text FROM pg_class c"
    " WHERE c.relnamespace = n.oid AND c.relkind = 'r' AND c.relowner = r.oid"
    " AND c.relname IN ('layout', 'records', 'leases', 'tenant_keys') ORDER BY c.relname),"
    " EXISTS (SELECT 1 FROM pg_proc p WHERE p.pronamespace = n.oid AND p.proname = 'tenant'"
    " AND p.pronargs = 0 AND p.proowner = r.oid)"
    " FROM pg_namespace n, pg_roles me, pg_roles r"
    " WHERE n.nspname = %s AND me.rolname = coalesce(%s::name, session_user)"
    " AND (r.oid = me.oid OR (NOT me.rolsuper AND pg_has_role(me.oid, r.oid, 'MEMBER')))"
    " ORDER BY r.oid <> me.oid, r.rolname"
)
# The predefined roles of the server's files and programs, and what each one allows. Their
# names cannot be taken: Postgres keeps every role name that starts with pg_ for itself.
_SERVER_ROLES = {
    "pg_read_server_files": "allowed to read every file the database server can, the "
    "tables' own data files among them (pg_read_server_files)",
    "pg_write_server_files": "allowed to write every file the database server can "
    "(pg_write_server_files)",
    "pg_execute_server_program": "allowed to run any program on the database server, as "
    "the server's own user (pg_execute_server_program)",
}
# What each of a list of roles, and PUBLIC ('public'), may use on the journal's objects:
# (holder, object, column, privilege) as in _NEEDS. USAGE and CREATE on the schema; the table
# privileges that are not a column's (DELETE, TRUNCATE, TRIGGER, and MAINTAIN, which Postgres
# 17 added: it allows LOCK TABLE); the column privileges (SELECT, INSERT, UPDATE, REFERENCES),
# column by column, whether granted for the table or the column; and EXECUTE on tenant().
_PRIVILEGES: LiteralString = (
    "WITH h(holder) AS (SELECT unnest(%s::name[]) UNION ALL SELECT 'public'::name),"
    " n AS (SELECT oid FROM pg_namespace WHERE nspname = %s),"
    " t AS (SELECT c.oid, c.relname FROM pg_class c, n WHERE c.relnamespace = n.oid"
    " AND c.relkind = 'r' AND c.relname IN ('layout', 'records', 'leases', 'tenant_keys'))"
    " SELECT h.holder::text, 'schema', NULL::text, p.privilege FROM h, n,"
    " unnest(ARRAY['USAGE', 'CREATE']) p(privilege)"
    " WHERE has_schema_privilege(h.holder, n.oid, p.privilege)"
    " UNION ALL SELECT h.holder::text, t.relname::text, NULL, p.privilege"
    " FROM h, t, unnest(%s::text[]) p(privilege)"
    " WHERE has_table_privilege(h.holder, t.oid, p.privilege)"
    " UNION ALL SELECT h.holder::text, t.relname::text, a.attname::text, p.privilege FROM h,"
    " t JOIN pg_attribute a ON a.attrelid = t.oid AND a.attnum > 0 AND NOT a.attisdropped,"
    " unnest(ARRAY['SELECT', 'INSERT', 'UPDATE', 'REFERENCES']) p(privilege)"
    " WHERE has_column_privilege(h.holder, t.oid, a.attnum, p.privilege)"
    " UNION ALL SELECT h.holder::text, 'tenant()', NULL, 'EXECUTE' FROM h, n, pg_proc f"
    " WHERE f.pronamespace = n.oid AND f.proname = 'tenant' AND f.pronargs = 0"
    " AND has_function_privilege(h.holder, f.oid, 'EXECUTE')"
)
_TABLE_ONLY = ("DELETE", "TRUNCATE", "TRIGGER")
# Who may use each privilege on the journal's objects: role names, and None for PUBLIC.
_Held = dict[tuple[str, str | None, str], set[str | None]]
_ORDER = (  # how problems are listed: objects, then privileges
    ("schema", "layout", "records", "leases", "tenant_keys", "tenant()"),
    ("CREATE", "USAGE", "SELECT", "INSERT", "UPDATE", "DELETE", "TRUNCATE", "REFERENCES",
     "TRIGGER", "MAINTAIN", "EXECUTE"),
)  # fmt: skip

# ---- The statements -----------------------------------------------------------------------
# {records}, {leases}, {layout} and {tenant} are the journal's tables and function, filled in
# by psycopg.sql as quoted identifiers; each %s is a parameter, sent apart from the
# statement. So no schema name, tenant, key or run id ever becomes part of the SQL.

# What the server may write out about a statement's parameters, and so about a tenant's key
# (a parameter of _SETTINGS) and every record's text (a parameter of each append). Postgres
# decides it when it binds the statement to its values (Bind), from the settings in force at
# that moment, before any of the statement runs:
# * log_parameter_max_length_on_error: how much of each parameter an error, and any message
#   raised while the statement runs, quotes in its CONTEXT ("unnamed portal with
#   parameters: $1 = ..."). That error reaches the server log, and the journal's own
#   StorageError and its logged warnings. 0 quotes none;
# * debug_print_parse, debug_print_rewritten, debug_print_plan: whether the server logs each
#   statement's trees, at LOG, which the server log keeps. Postgres plans a statement sent
#   with parameters at Bind, with their values in the plan as constants, so a logged plan
#   holds the key and the record. (The parse and rewritten trees are made before Bind, and
#   hold $1, not the value; those two are pinned as well, since it costs nothing, for any
#   value that is ever written into a statement's text.)
# Any role may set all four for itself, also as the default of every new session of the role
# (ALTER ROLE CURRENT_USER SET ...), every client's workers included, and so may a session of
# the application's role that holds no key at all. So the journal pins them before it binds
# any statement, twice over:
# * at connect, in libpq's startup options (_connect_options), which beat a role's defaults
#   (not where a libpq service is named and the string gives no options of its own);
# * and at the start of every transaction, in the same message as BEGIN (_BEGIN): a pooler
#   in transaction mode may drop the startup options, or refuse them (_open), and its server
#   connections start with the role's defaults. That statement has no parameters, so it
#   costs no extra round trip, and it holds until the transaction ends.
# Setting them inside _SETTINGS instead, as until the fourth check, came too late for the
# statement that carries the key: it is bound before any of its set_config calls runs (V2-1).
_PINS: tuple[tuple[str, str], ...] = (
    ("log_parameter_max_length_on_error", "0"),
    ("debug_print_parse", "off"),
    ("debug_print_rewritten", "off"),
    ("debug_print_plan", "off"),
)
_PIN_OPTIONS = " ".join(f"-c {name}={value}" for name, value in _PINS)
_PIN: LiteralString = "; ".join(f"SET LOCAL {name} = {value}" for name, value in _PINS)

# Every transaction pins READ COMMITTED, whatever the role's or the database's default: each
# statement then sees what other transactions committed before it started, which the take
# and the append below rely on. (Under REPEATABLE READ or SERIALIZABLE, a lease race or two
# appends to different runs could fail with a serialization error instead.) And each says
# whether it writes: a role may make its sessions read-only by default
# (default_transaction_read_only), and every write would fail. Then the pins above, in the
# same message (psycopg sends a statement without parameters as one simple query).
_BEGIN: LiteralString = "BEGIN ISOLATION LEVEL READ COMMITTED READ WRITE; " + _PIN
_BEGIN_READ_ONLY: LiteralString = "BEGIN ISOLATION LEVEL READ COMMITTED READ ONLY; " + _PIN

# Run in every transaction right after BEGIN and the pins, for that transaction alone (the
# "true" of set_config):
# * a search_path of pg_catalog's only (pg_temp, last, holds no function), so that each
#   function and operator the transaction's statements name is pg_catalog's, whatever the
#   role's own search_path holds. The statement itself names each in full, since it is read
#   before the setting takes effect: it hands the tenant's key to set_config();
# * the tenant that row-level security filters on, and its key;
# * how long a statement waits for a lock that another transaction holds;
# * how long the transaction may sit idle, waiting for this journal's next statement, before
#   the database ends it: a worker frozen in the middle of a transaction (a pause, a
#   suspended laptop) must not keep its locks, and so the run, for good;
# * synchronous_commit, turned back on if the server or the role turned it off, because an
#   append must be on disk before it returns. Every other value already waits for the local
#   disk, and is kept;
# * and what a role may set for itself that would break the journal. Any role may set
#   defaults for its own sessions (ALTER ROLE CURRENT_USER SET ...), which every new session
#   of the role then starts with, every client's workers included, until someone resets
#   them; so one worker could stop them all. With row_security off, every statement on the
#   tables fails (closed: no row is shown). With quote_all_identifiers on, the catalog
#   prints names quoted, and a new connection's checks find tables install() did not make.
#   What the server writes out about parameters is not set here: this statement carries
#   the key, and it would be bound before any of its set_config calls ran. That is pinned
#   before it (_PINS). (statement_timeout, and the timeouts that end a whole session, are
#   left alone: an administrator's own limits look the same, and with the pins a statement
#   they end shows no parameter. ADR 0008, decision 5, lists what a role can still do to
#   its sessions.)
_SETTINGS: LiteralString = (
    "SELECT pg_catalog.set_config('search_path', 'pg_catalog, pg_temp', true),"
    " pg_catalog.set_config('row_security', 'on', true),"
    " pg_catalog.set_config('quote_all_identifiers', 'off', true),"
    " pg_catalog.set_config('meshloop.tenant', %s, true),"
    " pg_catalog.set_config('meshloop.tenant_key', %s, true),"
    " pg_catalog.set_config('lock_timeout', %s, true),"
    " pg_catalog.set_config('idle_in_transaction_session_timeout', %s, true),"
    " pg_catalog.set_config('synchronous_commit', CASE WHEN"
    " pg_catalog.current_setting('synchronous_commit') OPERATOR(pg_catalog.=) 'off'"
    " THEN 'on' ELSE pg_catalog.current_setting('synchronous_commit') END, true)"
)
_LAYOUT_VERSION: LiteralString = "SELECT version FROM {layout} WHERE id = 1"
_TENANT: LiteralString = "SELECT {tenant}()"
_LOAD: LiteralString = (
    "SELECT seq, record FROM {records} WHERE tenant = %s AND run_id = %s ORDER BY seq"
)
_LOAD_AFTER: LiteralString = (
    "SELECT seq, record FROM {records} WHERE tenant = %s AND run_id = %s AND seq > %s ORDER BY seq"
)
# The last record of each run, but for the runs whose last record is a run_finished (the
# pattern below, a parameter). "ids" steps from one run id to the next in the primary key's
# index, so the time this takes grows with the number of runs, not of records. A CTE that
# refers to itself may not order or limit its recursive part, so that part asks in a subquery.
_LAST_RECORDS: LiteralString = (
    "WITH RECURSIVE ids(run_id) AS ((SELECT run_id FROM {records} WHERE tenant = %(tenant)s"
    " ORDER BY run_id LIMIT 1) UNION ALL SELECT (SELECT r.run_id FROM {records} r"
    " WHERE r.tenant = %(tenant)s AND r.run_id > ids.run_id ORDER BY r.run_id LIMIT 1)"
    " FROM ids WHERE ids.run_id IS NOT NULL)"
    " SELECT ids.run_id, last.seq, last.record FROM ids CROSS JOIN LATERAL"
    " (SELECT r.seq, r.record FROM {records} r WHERE r.tenant = %(tenant)s"
    " AND r.run_id = ids.run_id ORDER BY r.seq DESC LIMIT 1) last"
    " WHERE last.record !~ %(finished)s"
)
# How dump_record starts a run_finished. Anchored, so that no text inside a record passes.
_FINISHED = r'^\{"v":[0-9]+,"seq":[0-9]+,"at":[^,]+,"event":\{"type":"run_finished"'
_MAX_SEQ = 2**63 - 1  # the largest bigint
_NEXT_SEQ: LiteralString = (
    "SELECT coalesce(max(seq) + 1, 0) FROM {records} WHERE tenant = %s AND run_id = %s"
)
_STORED: LiteralString = (
    "SELECT record FROM {records} WHERE tenant = %s AND run_id = %s AND seq = %s"
)
# A seq that another writer stored in the meantime is not an error here: the append then
# compares its record with the stored one, as a retry does.
_INSERT: LiteralString = (
    "INSERT INTO {records} (tenant, run_id, seq, record) VALUES (%s, %s, %s, %s)"
    " ON CONFLICT (tenant, run_id, seq) DO NOTHING"
)
# The run's lease row, made if it has none: epoch 0, held by nobody. If another transaction
# is making the same row right now, this waits for it to commit.
_LEASE_ROW: LiteralString = (
    "INSERT INTO {leases} (tenant, run_id, epoch, holder, expires_at)"
    " VALUES (%s, %s, 0, NULL, now()) ON CONFLICT (tenant, run_id) DO NOTHING"
)
# The run's lease, and whether it is live (held, and not run out by the database's clock),
# locked until the transaction ends. FOR SHARE makes a takeover (an UPDATE of the row) wait
# until this append has committed, and makes this read wait for a takeover that is
# committing. FOR KEY SHARE would not do: it lets an UPDATE of the columns outside the key
# through.
_LEASE_FOR_SHARE: LiteralString = (
    "SELECT holder, epoch, holder IS NOT NULL AND expires_at > now() FROM {leases}"
    " WHERE tenant = %s AND run_id = %s FOR SHARE"
)
# Take the run's lease if it is free (released, run out by the database's clock, or never
# taken), with the next epoch. One statement, so two takers can never both win: the second
# waits for the first's row lock, then finds the lease held. A live lease is skipped without
# waiting for its row or locking it, since the row as the statement found it already fails
# the WHERE. So lease() on a busy run answers at once and never holds up the holder's
# appends. No row back: the lease is held.
_TAKE: LiteralString = (
    "UPDATE {leases} SET epoch = epoch + 1, holder = %s,"
    " expires_at = now() + make_interval(secs => %s)"
    " WHERE tenant = %s AND run_id = %s AND (holder IS NULL OR expires_at <= now())"
    " RETURNING epoch"
)
# The time a lease has left is sent as seconds, not as an interval: psycopg cannot read an
# interval in every IntervalStyle that a role may choose for its sessions (iso_8601, say).
_HELD_BY: LiteralString = (
    "SELECT holder, epoch, extract(epoch FROM expires_at - now())::float8 FROM {leases}"
    " WHERE tenant = %s AND run_id = %s"
)
# A renewal or a release changes the lease only while it is still this holder's: one that
# another worker has taken over is left alone. (Holder names are random, so a name is only
# ever one lease; a renewal checks the epoch as well.)
#
# A renewal never waits for its row. Another transaction may hold it locked: this
# journal's own append (FOR SHARE until it commits), a takeover in progress, any session's
# SELECT ... FOR UPDATE. Then the row is skipped and nothing is changed, and the second
# column tells a lease that is still this holder's (busy: try again soon) from one that is
# not (lost). All of a journal's renewals take turns on one connection, so one that waited
# would hold up the others: with it skipped, the leases whose rows are locked never cost
# the others theirs. (A lock on the whole table still holds a renewal up, for lock_timeout
# at most: one that only the owner or a superuser can take, or a request for one that waits
# its turn, which any role that may name the table can make, and keep making: ADR 0008,
# decision 5.)
_RENEW: LiteralString = (
    "WITH locked AS (SELECT ctid FROM {leases}"
    " WHERE tenant = %s AND run_id = %s AND holder = %s AND epoch = %s"
    " FOR NO KEY UPDATE SKIP LOCKED),"
    " renewed AS (UPDATE {leases} SET expires_at = now() + make_interval(secs => %s)"
    " WHERE tenant = %s AND run_id = %s AND ctid IN (SELECT ctid FROM locked) RETURNING 1)"
    " SELECT EXISTS (SELECT 1 FROM renewed), EXISTS (SELECT 1 FROM {leases}"
    " WHERE tenant = %s AND run_id = %s AND holder = %s AND epoch = %s)"
)
_RELEASE: LiteralString = (
    "UPDATE {leases} SET holder = NULL, expires_at = now()"
    " WHERE tenant = %s AND run_id = %s AND holder = %s"
)
# What a renewal found: the lease extended, its row locked by another transaction for now
# (nothing changed), or the lease no longer this holder's.
_Renewal = Literal["kept", "busy", "lost"]
# How soon, at most, a renewal that found its row locked tries again. That lock is most often
# this journal's own append to the run, whose fence holds the row until it commits, a few
# milliseconds; appends to one run may follow one another closely, and a try only every
# renew_every / 10 (1 s by default) could find the row locked each time. A try is one short
# transaction that waits for nothing. Each try that finds the row locked again waits twice as
# long as the one before, up to renew_every / 10: a row kept locked for long (a takeover, or
# another session's SELECT ... FOR UPDATE) then costs about 10 / renew_every tries a second,
# once a second with the default renew_every of 10 s. Below a renew_every of 0.5 s that cap
# is under 50 ms itself, so there is nothing to back off from: every try comes renew_every /
# 10 after the last (33 a second, per locked row, at 0.3 s). A lease that short must be
# tried that often to be kept; a floor on the wait would eat into its margin instead.
_BUSY_RETRY_S = 0.05

# The longest run id, tenant or key, in bytes: a run id and a tenant at once still fit in
# one entry of the records' primary key, which Postgres caps at about 2.7 kB.
_MAX_KEY_BYTES = 1024
_APPLICATION_NAME = "meshloop-journal"
# Run first in install()'s transaction, for that transaction alone: a search_path of
# pg_catalog's only, so that each name install() writes without a schema is pg_catalog's,
# whatever the owner's session holds, and how long install() waits for any lock. That is
# the lock installs take turns on (_take_turns), and a table or a row of the catalog that
# install() must change while another session holds it (a repair, a migration, a grant).
# Changing a table needs it to itself, and the journals' statements queue behind that wait,
# so it must be short; install() fails and changes nothing after it. And names printed
# unquoted, as install() compares them, whatever the owner's role or the database sets
# (quote_all_identifiers, as in _SETTINGS).
_INSTALL_SETTINGS: LiteralString = (
    "SELECT pg_catalog.set_config('search_path', 'pg_catalog, pg_temp', true),"
    " pg_catalog.set_config('quote_all_identifiers', 'off', true),"
    " pg_catalog.set_config('lock_timeout', %s, true)"
)
_INSTALL_LOCK_TIMEOUT = "5s"


@dataclass(frozen=True, slots=True)
class _Lease:
    """A lease this journal holds or is taking: its holder name in the leases table, and the
    epoch it got (None while it is being taken)."""

    holder: str
    epoch: int | None = None


# ---- install and the tenants' keys -------------------------------------------------------------


async def install(conninfo: str, schema: str = "meshloop", *, grant_to: str | None = None) -> int:
    """Make the journal's tables and row-level security in ``schema``, or bring an older
    layout up to date. Returns the layout version, ``LAYOUT``.

    Run it as the role that should own the tables (a migration step at deploy time), not as
    the application. It is idempotent: on a schema that is already current it changes only
    what someone changed since: row-level security switched off, policies missing or
    changed, and the function that checks tenants' keys changed, are put back, and the
    grants are made exactly the journal's again. It first only looks, and takes no lock that
    a journal or the application's role can hold: where nothing changed, it changes nothing
    and returns. Only when it must change something do installs of one schema take turns (a
    lock that ends with the transaction), so two workers deploying at once cannot both make
    the tables. It is one transaction, so a failed install leaves the schema as it was. It
    waits 5 s at most for any lock, then fails with ``StorageError``.

    ``grant_to`` names the application's role. It gets exactly what the journal needs:
    ``USAGE`` on the schema (never ``CREATE``), ``SELECT`` and ``INSERT`` on the records
    (never ``UPDATE`` or ``DELETE``: the log is append-only), ``SELECT`` and ``INSERT`` on the
    leases and ``UPDATE`` of their three lease columns, and nothing on the tenants' keys.
    ``PUBLIC``, every role, gets nothing on the tables.

    Refused with ``LogError``, and left as they are: a database whose encoding is not UTF8;
    a schema that holds a journal table meshloop did not make (a table of one of its names,
    with other columns), or a policy on the journal's tables that it did not make; one
    installed by a newer meshloop; one whose tables and tenant() do not all have one owner;
    one in which every role may create objects (a role that may create objects there could
    make some that stand in for the journal's); and one where the application's role, even
    after this install, would reach more than that, or less: it is a superuser, is not held
    to row-level security, or owns the schema or a table, or may read or write the server's
    files or run programs there (``pg_read_server_files``, ``pg_write_server_files``,
    ``pg_execute_server_program``), or belongs to a role that does (even one it does not
    inherit from: it may still ``SET ROLE`` to it), or it holds more through a role it
    belongs to or through a grant that the tables' owner did not make, or lacks ``USAGE`` on
    a schema whose owner did not let the tables' owner grant it.
    """
    params = _parse_conninfo(conninfo)
    names = {"schema": sql.Identifier(_check_schema(schema))}
    if grant_to is not None:
        names["role"] = sql.Identifier(_check_role(grant_to))
    try:
        conn = await _open(conninfo, _connect_options(params))
    except psycopg.Error as exc:
        raise StorageError(f"could not connect to install the journal: {exc}") from exc
    try:
        # READ COMMITTED whatever the role's default, so that each statement sees what an
        # install that went first has committed.
        await conn.set_isolation_level(psycopg.IsolationLevel.READ_COMMITTED)
        async with conn.transaction():  # BEGIN, and COMMIT at the end (ROLLBACK on an error)
            await conn.execute(_INSTALL_SETTINGS, (_INSTALL_LOCK_TIMEOUT,))  # before any wait
            # First only look, taking no lock that a journal, or a session of the
            # application's role, can hold up: a schema that is already what install() makes
            # is left as it is. One that is not takes its turn, and then everything is read
            # again, after whatever an install that went first has done. The look is a
            # savepoint, rolled back before the turn is taken, so this install holds none of
            # the locks its reads took while it waits: else an install whose turn it is,
            # migrating the layout table (which needs the table to itself), and this one,
            # waiting for that turn, would each wait for the other.
            in_place = False
            async with conn.transaction() as look:
                in_place = await _put_in_place(conn, schema, names, grant_to, change=False)
                if not in_place:
                    raise psycopg.Rollback(look)
            if not in_place:
                await _take_turns(conn, schema, names)
                await _put_in_place(conn, schema, names, grant_to, change=True)
    except psycopg.errors.LockNotAvailable as exc:
        raise StorageError(
            f"could not install the journal in schema {schema!r}: it waited "
            f"{_INSTALL_LOCK_TIMEOUT} for a lock that another session holds or asked for "
            "first (another install() of this schema, a journal using a table that install() "
            "must change, or any session that keeps one of the journal's tables locked), so "
            "nothing was changed. Try again."
        ) from exc
    except psycopg.Error as exc:
        raise StorageError(
            f"could not install the journal in schema {schema!r}: {exc}. Nothing was "
            "changed: an install is one transaction."
        ) from exc
    finally:
        await conn.close()
    return LAYOUT


async def _put_in_place(
    conn: psycopg.AsyncConnection[TupleRow],
    schema: str,
    names: dict[str, sql.Identifier],
    grant_to: str | None,
    *,
    change: bool,
) -> bool:
    """Make the schema what install() makes: its tables, row-level security and grants. With
    ``change`` False, only look whether it already is, and change nothing: False at the
    first thing that is not. Either way, refuse (LogError, nothing changed) what install()
    must leave alone or must not grant to. True: the schema is what install() makes."""
    await _check_encoding(conn)
    cur = await conn.execute("SELECT 1 FROM pg_namespace WHERE nspname = %s", (schema,))
    if await cur.fetchone() is None:  # a schema made beforehand by a DBA is used as is
        if not change:
            return False
        await conn.execute(sql.SQL("CREATE SCHEMA {schema}").format(**names))
    if await _may_create(conn, schema, "public"):
        raise LogError(
            f"schema {schema!r}: every role may create objects in it (CREATE is granted to "
            "PUBLIC), and a role that may create objects there could make some that stand in "
            "for the journal's. Nothing was changed. Take it back (REVOKE CREATE ON SCHEMA "
            "... FROM PUBLIC), or give the journal a schema of its own."
        )
    found = await _installed_layout(conn, schema)
    if found > LAYOUT:
        raise LogError(
            f"schema {schema!r} has journal layout {found}; this meshloop knows layouts up "
            f"to {LAYOUT}. A newer meshloop installed it, so this one leaves it alone."
        )
    if found < LAYOUT:
        if not change:
            return False
        for statements in _MIGRATIONS[found:]:
            for statement in statements:
                await conn.execute(sql.SQL(statement).format(**names))
    await _check_columns(conn, schema)
    await _check_owners(conn, schema)
    if found < LAYOUT:
        await conn.execute(
            sql.SQL(
                "INSERT INTO {schema}.layout (id, version) VALUES (1, %s)"
                " ON CONFLICT (id) DO UPDATE SET version = excluded.version"
            ).format(**names),
            (LAYOUT,),
        )
    secured = await _secure(conn, schema, names, change=change)
    if not secured and not change:
        return False
    granted = await _grant(conn, schema, names, grant_to, change=change)
    if not granted and not change:
        return False
    problems = await _security_problems(conn, schema)
    if problems:  # what install() put in place does not read back as it should
        raise LogError(
            f"schema {schema!r}: once install() had put its row-level security in place, it "
            f"still read back otherwise ({'; '.join(problems)}). Nothing was changed. This "
            "Postgres may print the policies in a way this meshloop does not know: please "
            "report it."
        )
    return True


async def new_tenant_key(conninfo: str, tenant: str, schema: str = "meshloop") -> str:
    """Make a new key for ``tenant``, and return it.

    The key is what a journal for that client shows with each transaction:
    ``PostgresJournal(..., tenant=tenant, tenant_key=key)``. Keep it with the application's
    other secrets, and give it only to the workers that serve that client. The database
    keeps only its SHA-256, so it can never be read back from there. A tenant's new key
    replaces its old one, which stops working at once.

    Run it as the role that owns the journal's tables, like ``install()``: the
    application's role can neither read nor change the keys.
    """
    params = _parse_conninfo(conninfo)
    checked = _check_tenant(tenant)
    if checked is None:
        raise ConfigError("tenant must be a name: journals without a tenant need no key")
    table = sql.Identifier(_check_schema(schema), "tenant_keys")
    key = secrets.token_urlsafe(32)  # 256 random bits
    try:
        conn = await _open(conninfo, _connect_options(params))
        try:
            await conn.execute(
                sql.SQL(
                    "INSERT INTO {} (tenant, key_sha256) VALUES (%s, %s)"
                    " ON CONFLICT (tenant) DO UPDATE SET key_sha256 = excluded.key_sha256"
                ).format(table),
                (checked, hashlib.sha256(key.encode()).digest()),
            )
        finally:
            await conn.close()
    except psycopg.errors.UndefinedTable as exc:
        raise StorageError(
            f"schema {schema!r} holds no meshloop journal: run install() for it first"
        ) from exc
    except psycopg.Error as exc:
        raise StorageError(f"could not make a key for tenant {checked!r}: {exc}") from exc
    return key


async def _check_encoding(conn: psycopg.AsyncConnection[TupleRow]) -> None:
    cur = await conn.execute(
        "SELECT pg_encoding_to_char(encoding) FROM pg_database WHERE datname = current_database()"
    )
    row = await cur.fetchone()
    encoding = row[0] if row is not None else None
    if encoding != "UTF8":
        raise LogError(
            f"the database's encoding is {encoding!r}, not 'UTF8', so it cannot store every "
            "text a run may hold; nothing was changed. Keep the journal in a UTF8 database."
        )


async def _installed_layout(conn: psycopg.AsyncConnection[TupleRow], schema: str) -> int:
    """The layout installed in ``schema``: 0 when it holds no journal yet."""
    cur = await conn.execute(
        "SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace"
        " WHERE n.nspname = %s AND c.relname IN ('layout', 'records', 'leases', 'tenant_keys')",
        (schema,),
    )
    found = sorted(row[0] for row in await cur.fetchall())
    if not found:
        return 0
    if "layout" not in found:
        raise LogError(
            f"schema {schema!r} already holds {' and '.join(found)}, which meshloop did not "
            "make, so nothing was changed. Give the journal a schema of its own."
        )
    cur = await conn.execute(
        sql.SQL("SELECT version FROM {}.layout WHERE id = 1").format(sql.Identifier(schema))
    )
    row = await cur.fetchone()
    version = row[0] if row is not None else None
    # Every layout up to this meshloop's has all four tables.
    if type(version) is not int or version < 1 or (version <= LAYOUT and len(found) < 4):
        raise LogError(
            f"schema {schema!r} holds a damaged journal (layout {version!r}, tables "
            f"{', '.join(found)}), so nothing was changed"
        )
    return version


async def _check_columns(conn: psycopg.AsyncConnection[TupleRow], schema: str) -> None:
    """Refuse tables that are not, column for column, the ones install() makes."""
    cur = await conn.execute(_COLUMNS_NOW, (schema,))
    found: dict[str, list[tuple[str, str, bool, str | None]]] = {}
    for table, column, kind, not_null, collation in await cur.fetchall():
        named = _COLLATIONS.get(collation, f"collation {collation}")
        found.setdefault(table, []).append((column, kind, not_null, named))
    for table, columns in _COLUMNS.items():
        if tuple(found.get(table, ())) != columns:
            raise LogError(
                f"schema {schema!r}: its {table} table does not have the columns meshloop "
                "makes, so meshloop did not make it. Nothing was changed. Give the journal a "
                "schema of its own."
            )


async def _secure(
    conn: psycopg.AsyncConnection[TupleRow],
    schema: str,
    names: dict[str, sql.Identifier],
    *,
    change: bool,
) -> bool:
    """Put row-level security in place: on a new install, and again wherever it is not what
    install() makes (switched off, a policy dropped or changed, tenant() changed). A policy
    on the journal's tables that install() did not make is refused (LogError): it is not
    meshloop's to drop, and it may let a session reach a client's runs without its key.
    True if all of it was in place already. With ``change`` False it only looks: False at
    the first thing it would change, and nothing is changed.

    Only what differs is changed. ALTER TABLE and CREATE and DROP POLICY need the table to
    themselves for a moment, every worker may run install() as it starts, and no worker's
    start should hold up the others' appends. Making tenant() again rewrites its row in the
    catalog, which waits for any transaction that holds that row (a GRANT on the function,
    even one that is only a WARNING, holds it until it ends), so it too is made only when it
    differs. (_grant() takes EXECUTE on a new one back from PUBLIC.)
    """
    in_place = True
    function = await _tenant_now(conn, schema)
    if function is None or tuple(function[1:-1]) != _tenant_made(conn, schema):
        if not change:
            return False
        in_place = False
        body = sql.Literal(_tenant_body(conn, schema))
        await conn.execute(sql.SQL(_TENANT_FUNCTION).format(body=body, **names))
        function = await _tenant_now(conn, schema)
    cur = await conn.execute(_TABLES_NOW, (schema,))
    for table, enabled, forced, _ in await cur.fetchall():
        if table not in ("records", "leases") or (enabled and forced):
            continue
        if not change:
            return False
        in_place = False
        target = sql.Identifier(schema, table)
        if not enabled:
            await conn.execute(sql.SQL("ALTER TABLE {} ENABLE ROW LEVEL SECURITY").format(target))
        if not forced:
            await conn.execute(sql.SQL("ALTER TABLE {} FORCE ROW LEVEL SECURITY").format(target))
    made = _policies_made(str(function[0])) if function is not None else {}
    found = await _policies_now(conn, schema)
    theirs = [
        f"{name!r} on {table}" for table, name in sorted(found) if (table, name) not in _POLICIES
    ]
    if theirs:
        raise LogError(
            f"schema {schema!r}: its tables have policies that install() did not make "
            f"({', '.join(theirs)}), and a policy can let a session reach a client's runs "
            "without the client's key. Nothing was changed. Drop them (they are not "
            "meshloop's), or give the journal a schema of its own."
        )
    for (table, policy), statement in _POLICIES.items():
        now = found.get((table, policy))
        if now is not None and now == made.get((table, policy)):
            continue
        if not change:
            return False
        in_place = False
        if now is not None:  # changed: made again as install() makes it
            await conn.execute(
                sql.SQL("DROP POLICY {} ON {}").format(
                    sql.Identifier(policy), sql.Identifier(schema, table)
                )
            )
        await conn.execute(sql.SQL(statement).format(**names))
    return in_place


async def _check_security(conn: psycopg.AsyncConnection[TupleRow], schema: str) -> None:
    """Refuse a schema whose row-level security is not exactly what install() makes: there,
    the journal's tenant might keep no client's runs apart."""
    problems = await _security_problems(conn, schema)
    if problems:
        raise LogError(
            f"schema {schema!r}: {'; '.join(problems)}. So it may not keep clients apart. "
            "Run install() for it, as the tables' owner: it puts back what it made, and "
            "refuses what it did not make."
        )


async def _security_problems(conn: psycopg.AsyncConnection[TupleRow], schema: str) -> list[str]:
    """Where the schema's row-level security differs from what install() makes, one line
    each: none when it does not. The tables are known to be the journal's (_check_columns).

    Every policy is compared in full (its command, PERMISSIVE, its roles, and its USING and
    WITH CHECK expressions as Postgres prints them back), not only by name, and so is
    tenant() (its body, language, SECURITY DEFINER, volatility, search_path, what it returns
    and who owns it), and any other policy on the journal's tables is one too many."""
    problems: list[str] = []
    cur = await conn.execute(_TABLES_NOW, (schema,))
    tables = {row[0]: row[1:] for row in await cur.fetchall()}
    for table in "records", "leases":
        enabled, forced, _ = tables[table]
        if not enabled:
            problems.append(f"row-level security on its {table} table is switched off")
        elif not forced:
            problems.append(
                f"row-level security on its {table} table lets the tables' owner through"
            )
    made: dict[tuple[str, str], tuple[object, ...]] = {}  # the policies, once tenant() is known
    function = await _tenant_now(conn, schema)
    if function is None:
        problems.append("its function tenant(), which checks each tenant's key, is missing")
    else:
        printed, *definition, owner = function
        if tuple(definition) != _tenant_made(conn, schema):
            problems.append(
                "its function tenant(), which checks each tenant's key, is not the one "
                "install() makes"
            )
        if {table_owner for _, _, table_owner in tables.values()} != {owner}:
            problems.append("its tables and its function tenant() do not all have one owner")
        made = _policies_made(str(printed))
    found = await _policies_now(conn, schema)
    for (table, policy), now in sorted(found.items()):
        if (table, policy) not in _POLICIES:
            problems.append(
                f"row-level security on its {table} table: policy {policy!r} was not made by "
                "install()"
            )
        elif made and now != made[(table, policy)]:
            problems.append(
                f"row-level security on its {table} table: policy {policy!r} is not the one "
                "install() makes"
            )
    for table, policy in _POLICIES:
        if (table, policy) not in found:
            problems.append(
                f"row-level security on its {table} table: policy {policy!r} is missing"
            )
    return problems


async def _tenant_now(conn: psycopg.AsyncConnection[TupleRow], schema: str) -> TupleRow | None:
    """tenant() as the catalog has it (_TENANT_NOW), or None."""
    cur = await conn.execute(_TENANT_NOW, (schema,))
    return await cur.fetchone()


async def _policies_now(
    conn: psycopg.AsyncConnection[TupleRow], schema: str
) -> dict[tuple[str, str], tuple[object, ...]]:
    """Every policy on the journal's tables, by table and name, as _policies_made() has them."""
    cur = await conn.execute(_POLICIES_NOW, (schema,))
    return {(row[0], row[1]): tuple(row[2:]) for row in await cur.fetchall()}


def _tenant_body(conn: psycopg.AsyncConnection[TupleRow], schema: str) -> str:
    """tenant()'s body as install() makes it in ``schema``."""
    body: str = sql.SQL(_TENANT_BODY).format(schema=sql.Identifier(schema)).as_string(conn)
    return body


def _tenant_made(conn: psycopg.AsyncConnection[TupleRow], schema: str) -> tuple[object, ...]:
    """tenant() as install() makes it, as _TENANT_NOW reads it back between its name and its
    owner: its body, language, SECURITY DEFINER, STABLE, search_path, returns text, returns
    a set."""
    return (_tenant_body(conn, schema), "plpgsql", True, "s", [_TENANT_SEARCH_PATH], True, False)


async def _may_create(conn: psycopg.AsyncConnection[TupleRow], schema: str, role: str) -> bool:
    """Whether ``role`` ('public': every role) may create objects in the schema."""
    cur = await conn.execute(_MAY_CREATE, (role, schema))
    row = await cur.fetchone()
    return bool(row is not None and row[0])


def _install_key(schema: str) -> int:
    """The number of the lock that the first installs of ``schema`` take turns on."""
    digest = hashlib.sha256(b"meshloop install\0" + schema.encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=True)


async def _take_turns(
    conn: psycopg.AsyncConnection[TupleRow], schema: str, names: dict[str, sql.Identifier]
) -> None:
    """Wait until no other install() of the schema that changes something is running: such
    installs take turns, so that two never make the tables, or change the same row of the
    catalog, at once. An install that finds nothing to change never gets here.

    Once the tables are made, they take turns on the layout table (SHARE ROW EXCLUSIVE, which
    conflicts with itself): a lock that no journal waits for, since a journal only reads
    that table. The application's role can hold it up, though, with no privilege on the
    table at all (USAGE on the schema is enough): a statement it may never run, only
    PREPAREd (an UPDATE of the layout, say), keeps the lock of its parse (ROW EXCLUSIVE)
    until its transaction ends, and Postgres checks the privilege only when the statement
    runs. So a repair or a migration may wait its 5 s and fail, and is tried again. Before
    the tables are made, there is no table to take turns on, so installs take an advisory
    lock. Any role may take any advisory lock, and so keep the first install of a schema
    failing, after 5 s each time, but no install after it."""
    if not await _has_layout(conn, schema):
        await conn.execute("SELECT pg_advisory_xact_lock(%s)", (_install_key(schema),))
        if not await _has_layout(conn, schema):  # still the first install
            return
    await conn.execute(
        sql.SQL("LOCK TABLE {schema}.layout IN SHARE ROW EXCLUSIVE MODE").format(**names)
    )


async def _has_layout(conn: psycopg.AsyncConnection[TupleRow], schema: str) -> bool:
    cur = await conn.execute(_HAS_LAYOUT, (schema,))
    return await cur.fetchone() is not None


async def _check_owners(conn: psycopg.AsyncConnection[TupleRow], schema: str) -> None:
    """Refuse tables and a tenant() that do not all have one owner: install() can change only
    what its role owns, and the owner of one of them could change what the others check. (A
    journal refuses them too: _security_problems.)"""
    cur = await conn.execute(_OWNERS_NOW, (schema, schema))
    owners = [repr(row[0]) for row in await cur.fetchall()]
    if len(owners) > 1:
        raise LogError(
            f"schema {schema!r}: its tables and its function tenant() do not all have one "
            f"owner (they belong to {_listed(owners)}), so install() cannot change them all, "
            "and the owner of one could change what the others check. Nothing was changed. "
            "As a superuser, give them all to one role (ALTER TABLE ... OWNER TO ..., ALTER "
            "FUNCTION ... OWNER TO ...), and run install() as that role."
        )


async def _grant(
    conn: psycopg.AsyncConnection[TupleRow],
    schema: str,
    names: dict[str, sql.Identifier],
    grant_to: str | None,
    *,
    change: bool,
) -> bool:
    """Make the grants exactly the journal's: ``grant_to`` gets what _GRANTS gives, and PUBLIC
    nothing on the tables and tenant() (_TAKE_FROM_PUBLIC). Only when they are not that
    already: a GRANT or REVOKE rewrites the object's row in the catalog, so it waits for any
    transaction that holds that row, and any role that holds a privilege on the object can
    hold it (with a GRANT of its own, open, even one that is only a WARNING). True if they
    were that already. With ``change`` False it only looks: False if they were not, and
    nothing is changed.

    Then refuse (LogError) a ``grant_to`` that would reach more than that, or less, whatever
    install() grants it: see _acting() and _privileges(). Its rights elsewhere (granted to a
    role it belongs to, or to it or PUBLIC by a role other than the tables' owner) are not
    install()'s to take back, and a GRANT that Postgres refused with only a WARNING (on a
    schema whose owner did not let the tables' owner grant on it) leaves it lacking USAGE."""
    acting: list[str] = []
    if grant_to is not None:
        acting, everything = await _acting(conn, schema, grant_to)
        if everything:
            raise LogError(
                f"schema {schema!r}: the application's role {grant_to!r} "
                f"{'; '.join(everything)}, so whatever install() grants it, it reaches every "
                "client's runs, or can make itself able to. Nothing was changed. Give the "
                "application a role of its own that is none of these and belongs to no role "
                "that is; a schema made for the journal belongs to the tables' owner (ALTER "
                "SCHEMA ... OWNER TO ...)."
            )
    in_place = await _granted_now(conn, schema, grant_to) == _granted_by_install(grant_to)
    if not in_place:
        if not change:
            return False
        for statement in _TAKE_FROM_PUBLIC + (_GRANTS if grant_to is not None else ()):
            await conn.execute(sql.SQL(statement).format(**names))
    if grant_to is None:
        return in_place
    held = await _privileges(conn, schema, acting)
    beyond = _beyond(held, acting[0])
    if beyond:
        raise LogError(
            f"schema {schema!r}: the application's role {grant_to!r} {'; '.join(beyond)}, even "
            "after install() took back what the tables' owner had granted to it and to PUBLIC. "
            "That is more than the journal needs, and enough to reach a client's runs without "
            "its key, or to change or hold up the journal's tables. Nothing was changed. Take "
            "it back where it was granted (from the role the application's role belongs to, "
            "or as the role that granted it), or give the application a role of its own."
        )
    lacking = _lacking(held, acting[0])
    if lacking:
        raise LogError(
            f"schema {schema!r}: the application's role {grant_to!r} {'; '.join(lacking)}: "
            "install() could not grant it, and Postgres said so only with a WARNING (as on a "
            "schema whose owner did not let the tables' owner grant on it). Nothing was "
            "changed. Give the schema to the tables' owner (ALTER SCHEMA ... OWNER TO ...), "
            "or let it grant USAGE (GRANT USAGE ON SCHEMA ... TO ... WITH GRANT OPTION)."
        )
    return in_place


async def _granted_now(
    conn: psycopg.AsyncConnection[TupleRow], schema: str, role: str | None
) -> set[tuple[object, ...]]:
    cur = await conn.execute(_GRANTED_NOW, (schema, role))
    return {tuple(row) for row in await cur.fetchall()}


def _granted_by_install(role: str | None) -> set[tuple[object, ...]]:
    """What _GRANTED_NOW reads back once install() has made the grants (_GRANTS for ``role``,
    when one is named, and _TAKE_FROM_PUBLIC)."""
    if role is None:
        return set()
    whole = [("schema", "USAGE"), ("layout", "SELECT"), ("records", "SELECT")]
    whole += [("records", "INSERT"), ("leases", "SELECT"), ("leases", "INSERT")]
    whole += [("tenant()", "EXECUTE")]
    made = {(what, None, role, privilege, False) for what, privilege in whole}
    return made | {("leases", column, role, "UPDATE", False) for column in _LEASE_COLUMNS}


async def _acting(
    conn: psycopg.AsyncConnection[TupleRow], schema: str, role: str | None
) -> tuple[list[str], list[str]]:
    """Every role that ``role`` (the session's login role when None) may act as, itself
    first, and what lets any of them reach every client's runs, or make itself able to,
    whatever it is granted: one line each (_ACTING, _SERVER_ROLES)."""
    cur = await conn.execute(_ACTING, (schema, role))
    rows = await cur.fetchall()
    before_16 = conn.info.server_version < 160000
    found: list[str] = []
    for name, itself, superuser, bypass, replication, createrole, *owns in rows:
        schema_owner, tables, tenant_owner = owns
        what = ["a superuser"] if superuser else []
        if bypass:
            what.append("not held to row-level security (BYPASSRLS)")
        if replication:
            what.append("allowed to read every row through replication (REPLICATION)")
        if createrole and before_16:
            what.append(
                "allowed to grant itself any role but a superuser (CREATEROLE, before Postgres 16)"
            )
        if name in _SERVER_ROLES:
            what.append(_SERVER_ROLES[name])
        owned = ["the schema"] if schema_owner else []
        if tables:
            owned.append(f"its {_listed(tables)} table{'s' if len(tables) > 1 else ''}")
        if tenant_owner:
            owned.append("its function tenant()")
        if owned:
            what.append(f"the owner of {_listed(owned)}")
        if what:
            who = "is" if itself else f"belongs to role {name!r}, which is"
            found.append(f"{who} {'; '.join(what)}")
    return [row[0] for row in rows], found


async def _privileges(
    conn: psycopg.AsyncConnection[TupleRow], schema: str, holders: list[str]
) -> _Held:
    """Who of ``holders``, and PUBLIC (None), may use each privilege on the journal's objects
    (_PRIVILEGES), by (object, column, privilege) as in _NEEDS."""
    table_only = list(_TABLE_ONLY)
    if conn.info.server_version >= 170000:
        table_only.append("MAINTAIN")
    cur = await conn.execute(_PRIVILEGES, (holders, schema, table_only))
    held: _Held = {}
    for holder, what, column, privilege in await cur.fetchall():
        held.setdefault((what, column, privilege), set()).add(
            None if holder == "public" else holder
        )
    return held


def _beyond(held: _Held, me: str) -> list[str]:
    """What ``me`` may reach, itself or as a role it may act as (each holder in ``held``),
    beyond what install(grant_to=...) gives it: one line each, which says where it comes
    from."""
    return _lines({key: who for key, who in held.items() if key not in _NEEDS}, me, "holds")


def _lacking(held: _Held, me: str) -> list[str]:
    """What ``me`` itself may not use of what install(grant_to=...) gives it."""
    return _lines({key: set() for key in _NEEDS if me not in held.get(key, set())}, me, "lacks")


def _lines(found: _Held, me: str, verb: str) -> list[str]:
    """``found`` as lines, one per object, privilege and source, which name the columns when
    they are not all of the table's: "holds UPDATE (tenant, run_id) on its leases table
    (granted to PUBLIC)"."""
    grouped: dict[tuple[str, str, str], set[str | None]] = {}
    for (what, column, privilege), who in found.items():
        if None in who:
            source = " (granted to PUBLIC)"
        elif others := sorted(name for name in who if name is not None and name != me):
            source = (
                f" (through role{'s' if len(others) > 1 else ''} {', '.join(map(repr, others))})"
            )
        else:
            source = ""
        grouped.setdefault((what, privilege, source), set()).add(column)
    lines = []
    objects, privileges = _ORDER
    for what, privilege, source in sorted(
        grouped, key=lambda k: (objects.index(k[0]), privileges.index(k[1]), k[2])
    ):
        if (what, privilege) == ("schema", "CREATE"):
            lines.append(f"may create objects in it{source}")
            continue
        columns = [name for name, *_ in _COLUMNS.get(what, ())]
        named = [name for name in columns if name in grouped[(what, privilege, source)]]
        part = f" ({', '.join(named)})" if named and len(named) < len(columns) else ""
        where = {"schema": "the schema", "tenant()": "its function tenant()"}.get(
            what, f"its {what} table"
        )
        lines.append(f"{verb} {privilege}{part} on {where}{source}")
    return lines


def _listed(items: list[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


# ---- The journal ------------------------------------------------------------------------------


class _Line:
    """One connection of a journal, opened on first use, and the lock its transactions take
    turns on. A journal has two: one for its work, and one for renewing the leases it holds,
    so that a renewal never waits behind the journal's loads and appends. The renewals'
    connection is closed again when the journal holds no lease."""

    def __init__(self) -> None:
        self.conn: psycopg.AsyncConnection[TupleRow] | None = None
        self.lock = asyncio.Lock()


class PostgresJournal:
    """Every run's log in one Postgres schema, for every worker that can reach the database.

    Each operation is one short transaction on the journal's own connection, which it opens
    on first use and again after one was lost. The operations of one journal take turns on
    that connection, so make one journal per worker (or per client, with ``tenant``), not one
    per run. Renewals of the leases it holds run on a second connection of their own, so
    they never wait behind its other work; that one is open while the journal holds a lease.
    A journal works on one event loop at a time; when the loop changes (``asyncio.run``
    starts a new one on each call), it opens new connections there.

    Connect it as the role that ``install(grant_to=...)`` names, never as the tables' owner
    or a superuser: a journal refuses a schema in which its role may create objects.

    Every setting a transaction needs is set inside it, for it alone (``SET LOCAL`` and
    ``set_config(..., true)``), and the journal prepares no statements, so it also works
    through a connection pooler in transaction mode (PgBouncer, Supavisor). It also sends
    the settings that keep the tenant's key and the records out of the server's log and out
    of errors as startup options (``-c ...``, after any the connection string, or else
    ``PGOPTIONS``, gives; none when a libpq service is named and the string gives none, so
    that the service file's own are used); a pooler that refuses those gets a second
    connection without them, and a warning.

    Close it when you are done: ``await journal.aclose()``, or ``async with
    PostgresJournal(...) as journal``. An ``Agent`` never closes the journal it is given,
    because other agents may share it.
    """

    def __init__(
        self,
        conninfo: str,
        *,
        schema: str = "meshloop",
        tenant: str | None = None,
        tenant_key: str | None = None,
        lease_ttl: float = 30.0,
        renew_every: float | None = None,
        lock_timeout: float = 5.0,
    ) -> None:
        """
        Args:
            conninfo: where the database is, as psycopg takes it: a URI
                (``postgresql://user@host/db``) or ``key=value`` pairs. It may hold a
                password, so the journal never shows it, not even in ``repr``.
            schema: the schema ``install()`` made the tables in.
            tenant: the client whose runs this journal reads and writes. Row-level security
                keeps every other client's runs out of its reach. None: the runs of no
                client, which every journal without a tenant shares.
            tenant_key: the tenant's key, as ``new_tenant_key()`` returned it: the proof
                that this journal acts for ``tenant``. Required with a tenant, and never
                shown. A key that is not the tenant's is ``ConfigError`` at the first use.
            lease_ttl: seconds a lease lasts without a renewal, on the database's clock. A
                worker that dies keeps its runs this long.
            renew_every: seconds between renewals of a held lease. Default ``lease_ttl / 3``.
            lock_timeout: seconds a statement waits for a lock that another transaction
                holds before it fails with ``StorageError``.
        """
        params = _parse_conninfo(conninfo)
        self.schema = _check_schema(schema)
        self.tenant = _check_tenant(tenant)
        key = _check_tenant_key(self.tenant, tenant_key)
        self.lease_ttl = _seconds("lease_ttl", lease_ttl)
        self.renew_every = (
            self.lease_ttl / 3 if renew_every is None else _seconds("renew_every", renew_every)
        )
        self.lock_timeout = _seconds("lock_timeout", lock_timeout)
        if self.renew_every + self.lock_timeout >= self.lease_ttl:
            raise ConfigError(
                f"lease_ttl ({self.lease_ttl:g} s) must be longer than renew_every "
                f"({self.renew_every:g} s) plus lock_timeout ({self.lock_timeout:g} s): a "
                "renewal can wait lock_timeout for a lock on the whole leases table (an "
                "install() that changes it) and must still land before the lease runs out. "
                "Raise lease_ttl, or lower the other two."
            )
        self._conninfo = conninfo
        self._options = _connect_options(params)
        self._names = {
            "records": sql.Identifier(self.schema, "records"),
            "leases": sql.Identifier(self.schema, "leases"),
            "layout": sql.Identifier(self.schema, "layout"),
            "tenant": sql.Identifier(self.schema, "tenant"),
        }
        self._tenant = self.tenant or ""  # what the rows and the setting hold
        # A transaction may sit idle as long as another one may wait for its locks.
        wait = f"{max(1, round(self.lock_timeout * 1000))}ms"
        self._settings = (self._tenant, key, wait, wait)
        self._work, self._renewals = _Line(), _Line()
        self._loop: asyncio.AbstractEventLoop | None = None  # the loop the connections are on
        self._pid = os.getpid()
        self._leases: dict[str, _Lease] = {}  # runs this journal holds or is taking

    def __repr__(self) -> str:
        return f"PostgresJournal(schema={self.schema!r}, tenant={self.tenant!r})"

    def _shares_store(self, other: PostgresJournal) -> bool:  # see journal.same_store
        """Not when the two name their database in other words: nobody can say then."""
        same_runs = (self.schema, self.tenant) == (other.schema, other.tenant)
        return same_runs and self._conninfo == other._conninfo

    # ---- the protocol ----------------------------------------------------------------

    @contextlib.asynccontextmanager
    async def lease(self, run_id: str) -> AsyncIterator[None]:
        """Hold the run until the block ends, against every other journal and process.

        A run whose lease is held and has not run out raises ``RunBusyError`` at once,
        without waiting. Otherwise the lease is taken with the run's next epoch, renewed
        every ``renew_every`` seconds while the block runs, and released when it ends,
        however it ends. A release keeps the epoch, so the next holder's is higher. (A lease
        that has run out while its holder's append is still in flight is taken once that
        append has committed; after ``lock_timeout`` of waiting, that is ``RunBusyError``
        too.)

        A lease that is lost all the same (this worker was paused for longer than
        ``lease_ttl`` and another one took the run) is not given back: this journal's
        appends to the run raise ``FencedError`` from then on, and its release leaves the
        new holder's lease alone.
        """
        _check_id(run_id)
        self._after_fork()
        if run_id in self._leases:
            raise _busy(run_id, "another caller in this process")
        holder = _new_holder()
        self._leases[run_id] = _Lease(holder)
        try:
            try:
                epoch = await self._take(run_id, holder)
            except RunBusyError:
                raise
            except BaseException:
                # The lease may have been taken before the failure (a cancel, a connection
                # lost during COMMIT): release it. A release of a lease never taken does
                # nothing.
                await self._release(run_id, holder)
                raise
            self._leases[run_id] = _Lease(holder, epoch)
            stop = asyncio.Event()
            renewer = asyncio.create_task(
                self._keep(run_id, holder, epoch, stop), name=f"meshloop-lease-{run_id}"
            )
            try:
                yield
            finally:
                stop.set()  # never cancelled: a renewal in flight finishes first
                try:
                    await renewer
                finally:
                    await self._release(run_id, holder)
        finally:
            del self._leases[run_id]
            if not self._leases:
                await self._close_idle_renewals()

    async def load(self, run_id: str) -> list[Record]:
        """Every record of the run, in ``seq`` order. An unknown run has none.

        A read in a read-only transaction: it writes nothing and creates nothing, needs no
        lease and takes none, so it may run at any time, from any worker, while others
        write. A record this meshloop cannot read exactly, and a log with a hole in it, are
        ``LogError``.
        """
        if not isinstance(run_id, str):
            raise TypeError(f"run_id must be a str, not {type(run_id).__name__}")
        return await self._load(run_id, _LOAD, 0)

    async def load_after(self, run_id: str, after_seq: int) -> list[Record]:
        """The records of the run with a ``seq`` above ``after_seq``, read as ``load`` reads
        them, without reading the ones before (see ``journal.read_after``)."""
        return await self._load(run_id, _LOAD_AFTER, after_seq + 1, min(after_seq, _MAX_SEQ))

    async def _load(self, run_id: str, query: LiteralString, start: int, *seq: int) -> list[Record]:
        if not _storable(run_id):
            return []  # no record can ever be stored under this id
        try:
            async with self._transaction(read_only=True) as conn:
                cur = await conn.execute(self._sql(query), (self._tenant, run_id, *seq))
                rows = await cur.fetchall()
        except psycopg.Error as exc:
            raise StorageError(f"run {run_id!r}: could not read its log: {exc}") from exc
        return _records(run_id, rows, start)

    async def unfinished(self, limit: int | None = None, *, paused: bool = False) -> list[str]:
        """The ids of the tenant's runs that have not ended, as ``MemoryJournal.unfinished``
        says. It reads the last record of each run, in one read-only transaction. A run whose
        last record is damaged is in the list, unless that record still starts as a
        ``run_finished``: then the run did end, and only ``load`` reports the damage. A journal
        sees one tenant, so a sweep over every client opens a journal for each."""
        _check_limit(limit)
        try:
            async with self._transaction(read_only=True) as conn:
                cur = await conn.execute(
                    self._sql(_LAST_RECORDS), {"tenant": self._tenant, "finished": _FINISHED}
                )
                rows = await cur.fetchall()
        except psycopg.Error as exc:
            raise StorageError(f"could not look for open runs: {exc}") from exc
        found: list[tuple[str, Event | None]] = []
        for run_id, seq, text in rows:
            try:
                found.append((run_id, _parse(run_id, seq, text).event))
            except LogError:
                found.append((run_id, None))  # damaged: nothing shows that the run ended
        return _open_runs(found, limit, paused)

    async def append(self, run_id: str, record: Record) -> None:
        """Store one record, in one transaction that is durable when this returns.

        Raises ``FencedError`` (a ``LogError``) when the caller may not write the run: its
        lease was taken over, or another caller holds a lease and this one has none. Raises
        ``LogError`` when the write rule refuses the record, or when the record would not
        read back as the same record; nothing is stored then. Raises ``StorageError`` when
        the database fails: the transaction was rolled back, or the connection was lost
        before its outcome was known. Either way the same append can be retried, because a
        record that did land is then recognised as a retry.
        """
        _check_id(run_id)
        text = _encode(run_id, record)
        try:
            await self._append(run_id, record, text)
        except psycopg.Error as exc:
            raise StorageError(
                f"run {run_id!r}: could not store seq {record.seq}: {exc}. Retrying the same "
                "append is safe: a record that did land is then recognised as a retry."
            ) from exc

    async def aclose(self) -> None:
        """Close the journal's connections, once the transaction in progress on each (if
        any) has ended. The journal keeps working: it opens new connections when it is used
        again."""
        for line in self._work, self._renewals:
            async with self._turn(line):
                await self._close(line)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    # ---- writes -----------------------------------------------------------------------

    async def _append(self, run_id: str, record: Record, text: str) -> None:
        async with self._transaction() as conn:
            await self._fence(conn, run_id)
            cur = await conn.execute(self._sql(_NEXT_SEQ), (self._tenant, run_id))
            row = await cur.fetchone()
            next_seq = int(row[0]) if row is not None else 0
            if record.seq > next_seq:
                raise LogError(
                    f"run {run_id!r}: seq {record.seq} leaves a gap; the next seq is {next_seq}"
                )
            if record.seq == next_seq:
                event = record.event
                if record.seq == 0 and isinstance(event, RunStarted) and event.run_id != run_id:
                    raise LogError(
                        f"run {run_id!r}: its run_started names run {event.run_id!r}. "
                        "A run's first event must name the run it is written to."
                    )
                cur = await conn.execute(
                    self._sql(_INSERT), (self._tenant, run_id, record.seq, text)
                )
                if cur.rowcount == 1:
                    return  # stored; COMMIT makes it durable
            # The seq is taken: by this very record (a retry), or by another writer's.
            stored = await self._stored(conn, run_id, record.seq)
        # Compared after COMMIT, so that the transaction never sits idle while a large
        # stored record is parsed: the database ends a transaction that sits idle for
        # lock_timeout. Nothing it did needs undoing: on this path it stored no record. The
        # same text is a retry of the same record, so it needs no parsing at all.
        if stored != text and _parse(run_id, record.seq, stored).event != record.event:
            raise LogError(
                f"run {run_id!r}: seq {record.seq} already holds a different event; "
                "another writer is appending to this run. Drive a run from one place at a "
                "time: hold journal.lease(run_id) while you write it."
            )

    async def _fence(self, conn: psycopg.AsyncConnection[TupleRow], run_id: str) -> None:
        """Refuse the write unless this journal may write the run: it holds the run's lease
        at the epoch it got (even one that has run out, as long as nobody took the run), or
        it holds none and neither does anyone else. The lease row stays locked until the
        transaction ends, so nobody can take the run between this check and the commit."""
        mine = self._leases.get(run_id)
        if mine is None or mine.epoch is None:
            # A run that was never leased has no lease row to lock: make it first. A first
            # lease() then waits until this append has committed, as a takeover does,
            # instead of slipping in between this check and the insert.
            await conn.execute(self._sql(_LEASE_ROW), (self._tenant, run_id))
        cur = await conn.execute(self._sql(_LEASE_FOR_SHARE), (self._tenant, run_id))
        row = await cur.fetchone()
        if mine is not None and mine.epoch is not None:
            if row is not None and row[0] == mine.holder and row[1] == mine.epoch:
                return
            if row is None:
                now = "the run has no lease any more"
            elif row[0] is None:
                now = f"epoch {row[1]} was taken and released since"
            else:
                now = f"{_describe(row[0])} holds epoch {row[1]}"
            raise FencedError(
                f"run {run_id!r}: this journal's lease (epoch {mine.epoch}) ran out and "
                f"another caller took the run ({now}), so nothing was written. Stop driving "
                "the run; load() still reads it."
            )
        if row is not None and row[2]:
            raise FencedError(
                f"run {run_id!r} is leased by {_describe(row[0])} (epoch {row[1]}), and this "
                "append holds no lease, so nothing was written. Hold journal.lease(run_id) "
                "while you write a run."
            )

    async def _stored(
        self, conn: psycopg.AsyncConnection[TupleRow], run_id: str, seq: int
    ) -> object:
        """The text stored at a seq that is taken."""
        cur = await conn.execute(self._sql(_STORED), (self._tenant, run_id, seq))
        row = await cur.fetchone()
        if row is None:
            raise LogError(
                f"run {run_id!r} has no seq {seq}, though a later one exists: its records "
                "were deleted or edited"
            )
        return row[0]

    # ---- leases ---------------------------------------------------------------------------

    async def _take(self, run_id: str, holder: str) -> int:
        """Take the run's lease for ``holder`` and return its epoch, or raise RunBusyError."""
        step = "connect"  # what the statement in flight does, for a lock wait that runs out
        try:
            async with self._transaction() as conn:
                step = "row"
                await conn.execute(self._sql(_LEASE_ROW), (self._tenant, run_id))
                step = "take"
                cur = await conn.execute(
                    self._sql(_TAKE), (holder, self.lease_ttl, self._tenant, run_id)
                )
                taken = await cur.fetchone()
                if taken is not None:
                    return int(taken[0])
                cur = await conn.execute(self._sql(_HELD_BY), (self._tenant, run_id))
                held = await cur.fetchone()
        except psycopg.errors.LockNotAvailable as exc:
            if step == "take" or (step == "row" and _waited_for_the_row(exc)):
                # The lease was free by the clock, but its row stayed locked for lock_timeout.
                raise _busy(
                    run_id,
                    "a transaction that kept its lease row locked for lock_timeout (most "
                    "likely the last holder's append, still in flight)",
                ) from exc
            # Not this run's row: a whole table, which every run's statements wait for.
            raise StorageError(
                f"run {run_id!r}: could not take its lease: it waited lock_timeout for a lock "
                "on a whole table of the journal, which another session holds or asked for "
                "first (an install() that changes the table, or a session's request for a "
                "strong lock, waiting itself), so nothing was changed, and every journal's "
                f"statements on that table wait the same while it lasts: {exc}"
            ) from exc
        except psycopg.Error as exc:
            raise StorageError(f"run {run_id!r}: could not take its lease: {exc}") from exc
        if held is None or held[0] is None:  # let go between the two statements
            raise _busy(run_id, "another caller until a moment ago")
        left: float = held[2]
        raise _busy(
            run_id,
            f"{_describe(held[0])}, whose lease (epoch {held[1]}) runs {left:.1f} s more "
            "unless it is renewed",
        )

    async def _keep(self, run_id: str, holder: str, epoch: int, stop: asyncio.Event) -> None:
        """Renew the lease every ``renew_every`` seconds until ``stop`` is set, or until it
        is found taken over. A renewal that fails is tried again after a tenth of
        ``renew_every``, not a whole one: the lease runs out ``lease_ttl`` after the last
        renewal that worked. One that finds the lease's row locked by another transaction is
        tried again sooner still (_BUSY_RETRY_S), and each time it finds it locked again, half
        as often, down to that tenth of ``renew_every`` (which, below a ``renew_every`` of
        0.5 s, is sooner than _BUSY_RETRY_S: then every try waits that tenth). A row kept
        locked for more than half of ``lease_ttl`` is logged, once."""
        loop = asyncio.get_running_loop()
        renewed, warned = loop.time(), False  # the take set the lease's time, as a renewal does
        busy = False  # whether the last try found the row locked
        delay = self.renew_every
        while not await _set_within(stop, delay):
            try:
                outcome = await self._renew(run_id, holder, epoch)
            except MeshloopError as exc:
                delay, busy = self.renew_every / 10, False
                logger.warning(
                    "run %r: could not renew its lease (epoch %d): %s. Trying again in %g s.",
                    run_id,
                    epoch,
                    exc,
                    delay,
                )
                continue
            if outcome == "lost":
                logger.warning(
                    "run %r: its lease (epoch %d) ran out and another worker took the run; "
                    "appends from this journal to it will be refused",
                    run_id,
                    epoch,
                )
                return
            if outcome == "busy":
                delay = min(self.renew_every / 10, 2 * delay if busy else _BUSY_RETRY_S)
                unrenewed = loop.time() - renewed
                if unrenewed > self.lease_ttl / 2 and not warned:
                    warned = True
                    logger.warning(
                        "run %r: another transaction keeps its lease row locked, so its lease "
                        "(epoch %d) has not been renewed for %.1f s; it runs out %g s after "
                        "the last renewal",
                        run_id,
                        epoch,
                        unrenewed,
                        self.lease_ttl,
                    )
                elif not busy:
                    logger.debug(
                        "run %r: its lease row is locked by another transaction; trying "
                        "again in %g s, then less and less often, up to every %g s",
                        run_id,
                        delay,
                        self.renew_every / 10,
                    )
                busy = True
                continue
            renewed, warned, busy, delay = loop.time(), False, False, self.renew_every

    async def _renew(self, run_id: str, holder: str, epoch: int) -> _Renewal:
        """Extend the lease if it is still this holder's at this epoch: "kept". "lost": it
        is not, and nothing was changed (a renewal never takes a run back). "busy": it is,
        but another transaction holds its row locked right now; nothing was changed, and the
        next try comes soon. It runs on the renewals' own connection, and never waits for a
        row lock (_RENEW)."""
        mine = (self._tenant, run_id, holder, epoch)
        try:
            async with self._transaction(renewal=True) as conn:
                cur = await conn.execute(
                    self._sql(_RENEW),
                    (*mine, self.lease_ttl, self._tenant, run_id, *mine),
                )
                row = await cur.fetchone()
        except psycopg.Error as exc:
            raise StorageError(f"run {run_id!r}: could not renew its lease: {exc}") from exc
        renewed, still_mine = row if row is not None else (False, False)
        return "kept" if renewed else "busy" if still_mine else "lost"

    async def _release(self, run_id: str, holder: str) -> None:
        """Release the lease if it is still this holder's, and keep its epoch. A failure is
        logged, not raised: everything the run wrote is stored, and the lease frees itself
        when it runs out."""
        try:
            async with self._transaction() as conn:
                await conn.execute(self._sql(_RELEASE), (self._tenant, run_id, holder))
        except (psycopg.Error, MeshloopError) as exc:
            logger.warning(
                "run %r: could not release its lease (%s); it frees itself within %g s",
                run_id,
                exc,
                self.lease_ttl,
            )

    # ---- the connections ---------------------------------------------------------------------

    @contextlib.asynccontextmanager
    async def _transaction(
        self, *, read_only: bool = False, renewal: bool = False
    ) -> AsyncIterator[psycopg.AsyncConnection[TupleRow]]:
        """Run the block as one transaction, committed when the block ends: on the journal's
        work connection, or with ``renewal`` on the one for renewals.

        When the block raises one of the journal's own refusals (a ``MeshloopError``), the
        transaction is rolled back and the connection kept. After any other failure (the
        database refused a statement, the connection was lost, a cancel arrived in the
        middle of a statement) the connection is closed, which rolls back whatever was
        open, and the next transaction opens a new one: a connection in an unknown state is
        never used again.
        """
        line = self._renewals if renewal else self._work
        async with self._turn(line):
            conn = await self._begin(line, read_only)
            try:
                await conn.execute(_SETTINGS, self._settings)
                yield conn
                await conn.execute("COMMIT")
            except MeshloopError:
                try:
                    await conn.execute("ROLLBACK")
                except BaseException:
                    await self._close(line)
                    raise
                raise
            except BaseException:
                await self._close(line)
                raise

    async def _begin(self, line: _Line, read_only: bool) -> psycopg.AsyncConnection[TupleRow]:
        """BEGIN a transaction, on the line's connection (opened first if need be).

        A connection that sat idle can be gone without the journal noticing: the database
        restarted, or a proxy closed it. When BEGIN finds it gone, nothing has run on it
        yet, so the journal opens a new connection and begins there, once. A failure on a
        new connection is a real failure."""
        begin = _BEGIN_READ_ONLY if read_only else _BEGIN
        reused = line.conn is not None
        try:
            conn = await self._connection(line)
            try:
                await conn.execute(begin)
            except psycopg.OperationalError:
                if not reused:
                    raise
                await self._close(line)
                conn = await self._connection(line)
                await conn.execute(begin)
        except BaseException:
            await self._close(line)
            raise
        return conn

    async def _connection(self, line: _Line) -> psycopg.AsyncConnection[TupleRow]:
        """The line's connection, opened on first use and after one was closed. A new
        connection is checked before it is used (_check_schema)."""
        if line.conn is None:
            # autocommit: the journal sends BEGIN and COMMIT itself. No prepared statements,
            # which a pooler in transaction mode cannot keep.
            conn = await _open(self._conninfo, self._options, prepare=False)
            try:
                await self._check_schema(conn)
            except BaseException:
                await conn.close()
                raise
            line.conn = conn
        return line.conn

    async def _check_schema(self, conn: psycopg.AsyncConnection[TupleRow]) -> None:
        """The schema holds the layout this meshloop writes, its tables are the ones
        install() makes, with row-level security exactly as install() makes it, this
        journal's role reaches no more there than install(grant_to=...) gives it (_acting,
        _privileges: it may not create objects there, for one), and this journal's key is
        its tenant's.

        One read-only transaction, which starts with the journal's settings like every
        other: a search_path of pg_catalog's only, among them. On an error, the caller
        closes the connection, which ends the transaction."""
        await conn.execute(_BEGIN_READ_ONLY)
        await conn.execute(_SETTINGS, self._settings)
        try:
            cur = await conn.execute(self._sql(_LAYOUT_VERSION))
        except psycopg.errors.UndefinedTable as exc:
            raise StorageError(
                f"schema {self.schema!r} holds no meshloop journal: run "
                "meshloop.journal_postgres.install() for it first, as the role that will own "
                "its tables"
            ) from exc
        row = await cur.fetchone()
        version = row[0] if row is not None else None
        if version != LAYOUT:
            newer = type(version) is int and version > LAYOUT
            raise LogError(
                f"schema {self.schema!r} has journal layout {version!r}, and this meshloop "
                f"writes layout {LAYOUT}. "
                + (
                    "A newer meshloop installed it, so this one leaves it alone."
                    if newer
                    else "Run install() to bring it up to date."
                )
            )
        await _check_columns(conn, self.schema)
        await _check_security(conn, self.schema)
        acting, problems = await _acting(conn, self.schema, None)
        if not problems:
            problems = _beyond(await _privileges(conn, self.schema, acting), acting[0])
        if problems:
            raise LogError(
                f"schema {self.schema!r}: this journal's role {'; '.join(problems)}. So it, or "
                "any role that shares these rights, could reach a client's runs without the "
                "client's key, change or hold up the journal's tables, or make objects that "
                "stand in for the journal's own. Connect as a role with only what "
                "install(grant_to=...) gives it, and run install() for that role, as the "
                "tables' owner: it takes back what the owner granted, and names the rest."
            )
        if self.tenant is not None:
            try:
                await conn.execute(self._sql(_TENANT))
            except psycopg.errors.InsufficientPrivilege as exc:
                raise ConfigError(
                    f"tenant {self.tenant!r}: {exc.diag.message_primary or exc}. Give the "
                    "journal the key that new_tenant_key() made for this tenant."
                ) from exc
        await conn.execute("COMMIT")

    async def _close(self, line: _Line) -> None:
        conn, line.conn = line.conn, None
        if conn is not None:
            await conn.close()

    async def _close_idle_renewals(self) -> None:
        """Close the renewals' connection once the journal holds no lease: the next lease's
        first renewal opens it again. A renewal in flight finishes first."""
        async with self._turn(self._renewals):
            if not self._leases:
                await self._close(self._renewals)

    @contextlib.asynccontextmanager
    async def _turn(self, line: _Line) -> AsyncIterator[None]:
        """Wait for this line's turn on its connection: one transaction at a time."""
        self._after_fork()
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            if self._loop is not None and self._loop.is_running():
                raise RuntimeError(
                    "this PostgresJournal is in use on another event loop right now; make "
                    "one journal per event loop"
                )
            # The first use, or the first since the event loop changed: an asyncio lock,
            # and the waits of a connection, belong to one loop. Both lines start over here.
            self._loop = loop
            for each in self._work, self._renewals:
                old, each.conn, each.lock = each.conn, None, asyncio.Lock()
                if old is not None:
                    await old.close()
        async with line.lock:
            yield

    def _after_fork(self) -> None:
        """After a fork(), start over in the child. Its copies of the connections share
        sockets with the parent's, so they are dropped without closing them: closing them
        would end the parent's sessions too (psycopg itself never closes a connection in a
        process that did not open it). And the parent's leases stay the parent's."""
        if self._pid != os.getpid():
            self._pid = os.getpid()
            self._work.conn = self._renewals.conn = None
            self._loop = None
            self._leases.clear()

    def _sql(self, statement: LiteralString) -> sql.Composed:
        """A statement with the journal's tables filled in as quoted identifiers."""
        return sql.SQL(statement).format(**self._names)


# ---- Records ------------------------------------------------------------------------------------


def _encode(run_id: str, record: Record) -> str:
    """The record as the JSON text the journal stores. Refused before anything is written
    when that text would not read back as this very record."""
    if record.seq < 0:
        raise LogError(f"run {run_id!r}: seq {record.seq} is negative; seqs count from 0")
    if type(record.v) is not int or record.v != SCHEMA_VERSION:
        raise LogError(
            f"run {run_id!r}: seq {record.seq} has schema version {record.v!r}; this "
            f"meshloop writes and reads version {SCHEMA_VERSION}, so nothing was written"
        )
    try:
        text = dump_record(record)
        text.encode()  # psycopg sends UTF-8, which cannot carry a lone surrogate
    except (PydanticSerializationError, UnicodeEncodeError) as exc:
        raise LogError(
            f"run {run_id!r}: seq {record.seq} ({record.event.type}) holds text that UTF-8 "
            f"cannot encode, such as a lone surrogate: {exc}. Nothing was written. Clean "
            "the text where it enters (meshloop.types.clean_text) before it is logged."
        ) from exc
    try:
        read_back = load_record(text)
    except LogError as exc:  # an integer of 5,000 digits, a field set by model_construct...
        raise LogError(
            f"run {run_id!r}: seq {record.seq} would be stored as a record that this "
            f"meshloop cannot read back ({exc}), so nothing was written"
        ) from None
    if read_back != record:  # a float that is NaN or infinite, which JSON writes as null...
        raise LogError(
            f"run {run_id!r}: seq {record.seq} would read back as a different record (JSON "
            "has no NaN or infinity, for one: they are written as null), so nothing was "
            "written"
        )
    return text


def _parse(run_id: str, seq: int, text: object) -> Record:
    """One stored record, read as strictly as every log line (``events.load_record``)."""
    if not isinstance(text, str):
        raise LogError(f"run {run_id!r}, seq {seq}: the stored record is not text")
    try:
        return load_record(text)
    except LogError as exc:
        raise LogError(f"run {run_id!r}, seq {seq}: {exc}") from None


def _records(run_id: str, rows: list[TupleRow], start: int = 0) -> list[Record]:
    """The run's rows from seq ``start`` on, in seq order, as records that belong together."""
    records: list[Record] = []
    for seq, text in rows:
        if seq != start + len(records):
            raise LogError(
                f"run {run_id!r} has seq {seq} where seq {start + len(records)} belongs: its "
                "records were deleted or edited"
            )
        record = _parse(run_id, seq, text)
        if record.seq != seq:
            raise LogError(
                f"run {run_id!r}: the row at seq {seq} holds the record of seq {record.seq}: "
                "its records were edited"
            )
        records.append(record)
    first = records[0].event if records and start == 0 else None
    if isinstance(first, RunStarted) and first.run_id != run_id:
        raise LogError(
            f"run {run_id!r} starts with the run_started of run {first.run_id!r}: its "
            "records were moved or edited"
        )
    return records


# ---- Checks and names ------------------------------------------------------------------------


def _parse_conninfo(conninfo: object) -> dict[str, Any]:
    if not isinstance(conninfo, str):
        raise ConfigError("conninfo must be a str: a postgresql:// URI or key=value pairs")
    try:
        return dict(conninfo_to_dict(conninfo))
    except psycopg.Error:
        pass
    # Raised out here, not in the except block: libpq's message may quote the string,
    # password and all, so it must not even ride along as this error's __context__.
    raise ConfigError("conninfo is not a connection string that libpq can read")


def _connect_options(params: dict[str, Any]) -> dict[str, Any]:
    """What the journal adds to the connection string of every connection it opens."""
    # Every text must arrive exactly as written, whatever the server's default encoding.
    options: dict[str, Any] = {"client_encoding": "UTF8"}
    if "application_name" not in params:  # shows a person which connections are the journal's
        options["application_name"] = _APPLICATION_NAME
    # The pins (_PINS), as startup options, which beat the role's defaults, after the
    # caller's own startup options, which are kept: of two values for one setting, the later
    # wins. libpq takes the caller's from the connection string (an empty options= too); if
    # the string has none, from the service it names (service=, or else PGSERVICE), if that
    # service gives some; and else from PGOPTIONS. Any options= the journal passes replaces
    # all three. So the journal merges what the string, or else PGOPTIONS, gives. Where a
    # service is named and the string gives none, it sends no startup options at all, and
    # libpq reads them from the service file, as it would without the journal: libpq looks
    # for that file in a system folder fixed when libpq was built, which nothing here can
    # see, so no reader of the file here could be sure to read the same one. That
    # connection then has the per-transaction pins alone (_BEGIN), as through a pooler that
    # drops startup options, and they hold alone (ADR 0008, decision 5).
    if "options" in params:
        given = params["options"]
    elif "service" in params or "PGSERVICE" in os.environ:
        return options
    else:
        given = os.environ.get("PGOPTIONS", "")
    options["options"] = f"{given} {_PIN_OPTIONS}".strip()
    return options


def _refuses_startup_options(message: str) -> bool:
    """Whether a connection's error is a pooler refusing startup options it does not know.
    PgBouncer: "FATAL:  unsupported startup parameter: options", or the same with "ERROR:"
    (the severity older releases give it). What counts: the text from the message's last
    "FATAL:" or "ERROR:" to its end names a startup parameter, is plain ASCII, and holds
    no quote mark. That matters: the application's role, with no tenant and no key, can
    make every new connection of its role fail with a FATAL that quotes a name it chose,
    newlines and all (a default of local_preload_libraries: 'could not access file
    "$libdir/plugins/<name>": No such file or directory'), and such a message must not pass
    for a pooler's. A name can hold a whole line of a pooler's refusal, under either
    severity, but the server's closing quote always follows it: '"' in English, a mark
    outside ASCII in some of the server's translations (German », French «). Only the last
    attempt counts: psycopg joins the failures of every address it tried into one message,
    the last one last, and nothing there marks where one address's text ends that the role
    could not write too. So a refusal from an address tried before another gets no second
    try (ADR 0008, decision 5). (No regex: a few linear scans of the text, however long a
    name the role chose.)"""
    at = max(message.rfind("FATAL:"), message.rfind("ERROR:"))
    if at < 0:
        return False
    last = message[at:]
    return (
        last.isascii()
        and not any(quote in last for quote in "\"'`")
        and "startup parameter" in last.lower()
    )


async def _open(
    conninfo: str, options: dict[str, Any], *, prepare: bool = True
) -> psycopg.AsyncConnection[TupleRow]:
    """A new connection, in autocommit, with ``options`` (_connect_options).

    A pooler may refuse startup options it does not know: PgBouncer refuses the connection
    ("unsupported startup parameter"), unless told to drop them (``ignore_startup_parameters
    = options``). Then this connects again without the pins, and logs a warning: every
    transaction of a journal pins them itself before it binds anything (_BEGIN), and that is
    what the journal relies on; the startup options are a second wall, where the server is
    reached directly. The caller's own startup options are kept, so a pooler that refuses
    those refuses the second try too. Only such a refusal of a connection that sent the
    pins is tried again (_refuses_startup_options); any other failure is raised as it is."""
    extra: dict[str, Any] = {} if prepare else {"prepare_threshold": None}
    pinned = options.get("options", "")
    try:
        return await psycopg.AsyncConnection.connect(conninfo, autocommit=True, **extra, **options)
    except psycopg.OperationalError as exc:
        if not pinned.endswith(_PIN_OPTIONS) or not _refuses_startup_options(str(exc)):
            raise
    # Out here, not in the except block, so that the refusal does not ride along as the
    # second try's __context__.
    given = pinned.removesuffix(_PIN_OPTIONS).strip()
    unpinned = {name: value for name, value in options.items() if name != "options"}
    if given:
        unpinned["options"] = given
    logger.warning(
        "the database, or a pooler in front of it, refused the journal's startup options "
        "(%s), so it connected without them. A journal still sets them in each of its "
        "transactions, before it sends a key or a record (install() and new_tenant_key() "
        "send neither). To stop this warning with PgBouncer, set ignore_startup_parameters "
        "= options.",
        _PIN_OPTIONS,
    )
    return await psycopg.AsyncConnection.connect(conninfo, autocommit=True, **extra, **unpinned)


def _check_id(run_id: object) -> None:
    if not isinstance(run_id, str):
        raise TypeError(f"run_id must be a str, not {type(run_id).__name__}")
    if not _storable(run_id):
        raise LogError(
            f"run id {run_id!r} cannot be stored in Postgres: it holds a NUL character or "
            f"text that UTF-8 cannot encode, or it is longer than {_MAX_KEY_BYTES} bytes. "
            "Use an id of plain text."
        )


def _storable(text: str) -> bool:
    """True if Postgres can keep ``text`` in a key: UTF-8 can encode it, it holds no NUL
    (a Postgres text cannot), and it is short enough for an index."""
    try:
        size = len(text.encode())
    except UnicodeEncodeError:
        return False
    return "\0" not in text and size <= _MAX_KEY_BYTES


def _check_tenant(tenant: object) -> str | None:
    if tenant is None:
        return None
    if not isinstance(tenant, str) or not tenant or not _storable(tenant):
        raise ConfigError(
            f"tenant must be None or a name of 1 to {_MAX_KEY_BYTES} bytes of UTF-8 text "
            f"without a NUL character, not {tenant!r}"
        )
    return tenant


def _check_tenant_key(tenant: str | None, key: object) -> str:
    """The key the journal shows with each transaction: '' for a journal without a tenant.
    A key is a secret, so no message here repeats it."""
    if tenant is None:
        if key is not None:
            raise ConfigError("tenant_key was given without a tenant: name its tenant too")
        return ""
    if not isinstance(key, str) or not key or not _storable(key):
        raise ConfigError(
            f"tenant {tenant!r} needs its key: tenant_key=..., the text that "
            "new_tenant_key() returned for it"
        )
    return key


def _check_schema(schema: object) -> str:
    name = _check_name("schema", schema)
    if name.startswith("pg_") or name == "information_schema":
        raise ConfigError(f"schema {name!r} is a name Postgres keeps for itself; choose another")
    return name


def _check_role(role: object) -> str:
    name = _check_name("grant_to", role)
    if name.lower() == "public":
        raise ConfigError("grant_to='public' would give every role the journal's privileges")
    return name


def _check_name(what: str, name: object) -> str:
    """A schema or role name. It is sent as a quoted identifier, so any text works, with
    two exceptions. Postgres cuts a name longer than 63 bytes short, so two such names could
    end up naming one schema. And psycopg reads a "%" in a statement as the start of a
    parameter, even inside a quoted name."""
    try:
        size = len(name.encode()) if isinstance(name, str) else 0
    except UnicodeEncodeError:
        size = 0
    if not isinstance(name, str) or not 0 < size <= 63 or "\0" in name or "%" in name:
        raise ConfigError(
            f"{what} must be a name of 1 to 63 bytes of UTF-8 text, without a NUL character "
            f"or a '%', not {name!r}"
        )
    return name


def _seconds(what: str, value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ConfigError(f"{what} must be a finite number of seconds above 0, not {value!r}")
    return float(value)


def _new_holder() -> str:
    """A name for one lease: ``<pid>@<host>/<random>``. The pid and host tell a person who
    holds a run; the random part makes the name unique to this lease."""
    return f"{os.getpid()}@{socket.gethostname()}/{secrets.token_hex(8)}"


def _describe(holder: str) -> str:
    who, _, _ = holder.rpartition("/")
    pid, at, host = who.partition("@")
    return f"process {pid} on {host}" if at else f"holder {holder!r}"


def _waited_for_the_row(exc: psycopg.errors.LockNotAvailable) -> bool:
    """Whether a lock wait that ran out in the insert of a run's lease row (_LEASE_ROW, a
    take's first statement on the leases) was for another transaction's change to that row,
    not for a lock on a whole table. Postgres says where a wait for a row was ("while
    inserting index tuple (0,1) in relation ...", in the server's language); a wait for the
    leases table says nothing, and one for the keys' table, inside the key check, names
    tenant(). (A take's later statements already hold the table's lock, so a wait there is
    always for the row, said or not: a second waiter for one row is not told.)"""
    context = exc.diag.context
    return context is not None and "tenant()" not in context


async def _set_within(event: asyncio.Event, seconds: float) -> bool:
    """Wait until ``event`` is set or ``seconds`` have passed. True if it is set."""
    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(seconds):
            await event.wait()
    return event.is_set()


__all__ = ["LAYOUT", "FencedError", "PostgresJournal", "install", "new_tenant_key"]
