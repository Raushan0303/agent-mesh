"""Helpers the eval modules share: ids, digests, JSON copies, and files that survive a crash.

``write_atomically`` writes a temporary file, syncs it, renames it over the target and syncs
the directory, so a reader, or a crash, sees the old file or the new one and never part of
either. ``Worker`` runs file work on one thread of its own, never on asyncio's default
executor, and a cancelled caller still waits for its work to end: a cancelled write has then
either landed or not started, and nothing writes after the caller has moved on.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import os
import re
import secrets
import threading
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from ..errors import ConfigError
from ..types import clean_text

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

T = TypeVar("T")

# Suite names and case ids are path segments of run ids (eval/<suite>/<case>/<trial>), so
# they cannot hold a "/", and they start with a letter or digit, so none is "." or "..".
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
# O_NOFOLLOW: a symbolic link planted at a record's path is refused, not followed.
_PLAIN = getattr(os, "O_BINARY", 0) | getattr(os, "O_CLOEXEC", 0)
_FLAGS = _PLAIN | getattr(os, "O_NOFOLLOW", 0)
_DETAIL_CHARS = 500


def check_id(kind: str, value: object) -> str:
    """``value`` if it is a valid suite name or case id, else ``ConfigError``."""
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ConfigError(
            f"{kind} {value!r} must be 1-64 letters, digits, '.', '_' or '-', starting with a "
            "letter or a digit: it is part of every run id and file name the eval writes"
        )
    return value


def canonical(value: Any) -> str:
    """One encoding per JSON value: sorted keys, no spaces, and no NaN or infinity, which
    JSON cannot hold and which never equal themselves. Raises TypeError or ValueError."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def digest(value: Any) -> str:
    """The first 16 hex digits of the SHA-256 of ``value``'s canonical JSON."""
    return hashlib.sha256(canonical(value).encode("utf-8", "surrogatepass")).hexdigest()[:16]


def json_copy(value: Any, what: str) -> Any:
    """A deep copy of ``value`` made of plain JSON values, or ``ConfigError``."""
    try:
        return json.loads(canonical(value))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ConfigError(
            f"{what} must be JSON values (str, int, float, bool, None, lists and "
            f"dicts with string keys): {exc}"
        ) from None


def safe_str(value: object) -> str:
    """``str(value)``, else ``repr(value)``, else a fixed text: never raises."""
    renderers: tuple[Callable[[object], str], ...] = (str, repr)
    for render in renderers:
        with contextlib.suppress(Exception):
            return clean_text(render(value))
    return f"<unprintable {type(value).__name__} object>"


def describe(exc: BaseException) -> str:
    """``Type: message`` for a report, the message cut to 500 characters."""
    return f"{type(exc).__name__}: {safe_str(exc)[:_DETAIL_CHARS]}"


def qualified_name(fn: Callable[..., Any]) -> str:
    """``module.qualname`` of a function, the identity a grader's spec can record."""
    module = getattr(fn, "__module__", None) or "?"
    name = getattr(fn, "__qualname__", None) or type(fn).__qualname__
    return f"{module}.{name}"


async def maybe_await(value: T | Awaitable[T]) -> T:
    if inspect.isawaitable(value):
        return await value
    return value


def being_cancelled() -> bool:
    """True when the current task is being cancelled from outside (``task.cancel()``), as
    opposed to a CancelledError that user code raised on its own."""
    task = asyncio.current_task()
    return task is None or task.cancelling() > 0


# ---- files ----------------------------------------------------------------------------


def write_atomically(
    path: Path, data: bytes, *, full_fsync: bool = False, mode: int = 0o600
) -> None:
    """Replace ``path`` with ``data``: a reader, or a crash, sees the old file or the new one.

    ``os.replace`` is atomic on POSIX and on Windows. The data is synced before the rename,
    and the directory after it, so the new name survives a power cut too. ``full_fsync``:
    on macOS, also make the drive flush its own cache (``F_FULLFSYNC``), as ``JsonlJournal``
    does when asked. ``mode``: the new file's permissions, less the umask, as for any file
    a program creates. The default keeps a store's records to their owner; a report, which
    CI hands around, passes 0o666.
    """
    directory = path.parent
    _make_directory(directory)
    temp = directory / f".{path.name}.{secrets.token_hex(8)}.tmp"
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _FLAGS, mode)
    try:
        try:
            view = memoryview(data)
            while view:  # os.write may write less than asked
                view = view[os.write(fd, view) :]
            _sync(fd, full_fsync)
        finally:
            os.close(fd)
        os.replace(temp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp)
        raise
    _sync_directory(directory)


def _sync(fd: int, full_fsync: bool) -> None:
    if full_fsync and fcntl is not None and hasattr(fcntl, "F_FULLFSYNC"):
        fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
    else:
        os.fsync(fd)


def read_file(path: Path, *, follow_symlinks: bool = False) -> bytes | None:
    """The file's bytes, or None when there is no file. A symbolic link is refused unless
    ``follow_symlinks``: a store's records never are one, but a report a person points CI at
    (``baseline.json -> reports/2026-12-01.json``) may well be."""
    try:
        fd = os.open(path, os.O_RDONLY | (_PLAIN if follow_symlinks else _FLAGS))
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "rb") as file:
        return file.read()


def _make_directory(directory: Path) -> None:
    """Create ``directory`` if needed, syncing the parent of each directory it creates."""
    if directory.is_dir():
        return
    missing = [p for p in (directory, *directory.parents) if not p.exists()]
    directory.mkdir(parents=True, exist_ok=True)
    for created in reversed(missing):
        _sync_directory(created.parent)


def _sync_directory(directory: Path) -> None:
    """fsync a directory, best effort: some platforms (Windows) cannot open one."""
    try:
        fd = os.open(directory, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
    except OSError:
        return
    try:
        with contextlib.suppress(OSError):
            os.fsync(fd)
    finally:
        os.close(fd)


class Worker:
    """One thread for a store's file work, started on first use."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None

    def _pool(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(1, thread_name_prefix=self._name)
            return self._executor

    async def call(self, work: Callable[..., T], *args: object) -> T:
        """Run ``work`` on the worker's thread and wait until it has finished, even when the
        caller is cancelled: a thread cannot be stopped. Work that ``close()`` dropped before
        it started runs on a new thread."""
        loop = asyncio.get_running_loop()
        cancelled = False
        while True:
            future = loop.run_in_executor(self._pool(), work, *args)
            while not future.done():
                try:
                    await asyncio.wait([future])  # unlike await, never cancels the work
                except asyncio.CancelledError:
                    cancelled = True
            if not future.cancelled():
                break
        if cancelled:
            future.exception()  # read it, or asyncio reports it as never retrieved
            raise asyncio.CancelledError
        return future.result()

    def close(self) -> None:
        """Stop the thread, without waiting for it. The worker starts a new one when used."""
        with self._lock:
            executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
