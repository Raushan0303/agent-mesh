"""The stdio transport: the client starts the server as a child process, and they exchange
one JSON-RPC message per line over the child's stdin and stdout.

What it guarantees:

* The child gets the variables you pass in ``env`` plus a short allowlist copied from this
  process (``PATH``, ``HOME``...), never the rest: an ``OPENAI_API_KEY`` in ``os.environ`` does
  not reach a third-party server. Values are never logged, and ``repr`` shows only names.
* stderr is read all the time (a full pipe would block the server) and only its last
  ``max_stderr_bytes`` are kept. stderr is never logged and never shown to the model.
* A line longer than ``max_message_bytes`` ends the connection instead of being buffered.
  Answers to the server's own requests are dropped while more than ``max_message_bytes``
  wait to be written, so a server that sends requests and never reads cannot make them
  pile up.
* ``close`` closes stdin, waits, sends SIGTERM, waits, then sends SIGKILL. On POSIX the
  signals go to the child's whole process group, so a wrapper such as ``npx`` cannot leave
  the real server running.
* The server is the process the client started. When it exits, for any reason (``close``,
  a crash, the OOM killer), what is left of its process group gets SIGTERM, then SIGKILL:
  helpers it started (a browser, a language server) do not outlive it. The connection then
  ends even if one of them held the server's output open, so a dead server is always seen
  as dead and started again on the next request.
* A request reports ``sent=False`` only when its bytes surely never reached the child. Once
  they were handed to the pipe, losing the child reports ``sent=True``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import sys
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from ..errors import ConfigError
from . import _jsonrpc as jsonrpc
from ._checks import is_seconds, is_whole, shown
from ._errors import MCPConnectionError, MCPError, MCPProtocolError
from ._secrets import credentials_in, named

logger = logging.getLogger("meshloop.mcp")

DEFAULT_MAX_MESSAGE_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_STDERR_BYTES = 64 * 1024
# Copied from this process into the child, as the official MCP SDKs do. Everything else,
# API keys included, stays out unless you pass it in env=.
if os.name == "nt":
    DEFAULT_INHERITED_ENV: tuple[str, ...] = (
        "APPDATA",
        "HOMEDRIVE",
        "HOMEPATH",
        "LOCALAPPDATA",
        "PATH",
        "PATHEXT",
        "PROCESSOR_ARCHITECTURE",
        "SYSTEMDRIVE",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "USERNAME",
        "USERPROFILE",
    )
else:
    DEFAULT_INHERITED_ENV = (
        "HOME",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "LOGNAME",
        "PATH",
        "SHELL",
        "TERM",
        "TMPDIR",
        "USER",
    )
# Shorter env values ("1", "true") are not secrets, and hiding them would garble the text.
_REDACT_MIN_CHARS = 6
_EXIT_WAIT_S = 0.5  # how long a lost connection waits for the exit code it reports
_KILL_WAIT_S = 5.0
_GROUP_POLL_S = 0.02  # how often a stop looks whether the process group is empty yet
_SKIP_WARNINGS = 3  # warnings for non-JSON lines on stdout before going quiet

OnMessage = Callable[[jsonrpc.Message], "jsonrpc.Message | None"]


class Stdio:
    """How to start an MCP server as a child process.

    ``args`` appear in ``repr`` and in the operating system's process list, so pass secrets
    in ``env``. ``inherit_env`` names the variables copied from this process (one name, or
    several); the default is ``DEFAULT_INHERITED_ENV``. ``shutdown_timeout_s`` is how long
    each step of stopping the server waits.
    """

    def __init__(
        self,
        command: str,
        *args: str,
        env: Mapping[str, str] | None = None,
        inherit_env: Iterable[str] = DEFAULT_INHERITED_ENV,
        cwd: str | os.PathLike[str] | None = None,
        max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
        max_stderr_bytes: int = DEFAULT_MAX_STDERR_BYTES,
        shutdown_timeout_s: float = 2.0,
    ) -> None:
        # What is handed to the operating system is checked here, as the operating system
        # will check it (_os_text): otherwise a NUL, or on POSIX a lone surrogate, would fail
        # only when the server starts, and not as a ConfigError.
        if not isinstance(command, str) or not command.strip():
            raise ConfigError("Stdio needs a command: the program that runs the MCP server")
        if not _os_text(command):
            raise ConfigError(f"Stdio's command must be text the system can take ({_OS_TEXT})")
        if not all(isinstance(a, str) and _os_text(a) for a in args):
            raise ConfigError(f"Stdio args must be strings the system can take ({_OS_TEXT})")
        self.command = command
        self.args = tuple(args)
        self.env = _checked_env(env or {})
        # One name is one name: tuple("PATH") would be ("P", "A", "T", "H"), so that PATH
        # would silently not be inherited.
        self.inherit_env = (inherit_env,) if isinstance(inherit_env, str) else tuple(inherit_env)
        if not all(isinstance(n, str) and _os_text(n) for n in self.inherit_env):
            raise ConfigError(
                f"Stdio inherit_env must name environment variables: strings ({_OS_TEXT})"
            )
        if cwd is not None and not _os_text(cwd):
            raise ConfigError(f"Stdio cwd must be None or a path (str, os.PathLike; {_OS_TEXT})")
        self.cwd = cwd
        if not (is_whole(max_message_bytes, 1024) and is_whole(max_stderr_bytes, 0)):
            raise ConfigError(
                "max_message_bytes must be a whole number of at least 1024, and "
                "max_stderr_bytes a whole number, 0 or more"
            )
        if not is_seconds(shutdown_timeout_s):
            raise ConfigError("shutdown_timeout_s must be a positive number of seconds")
        self.max_message_bytes = max_message_bytes
        self.max_stderr_bytes = max_stderr_bytes
        self.shutdown_timeout_s = shutdown_timeout_s

    def __repr__(self) -> str:
        parts = ", ".join(repr(part) for part in (self.command, *self.args))
        names = ", ".join(sorted(self.env))
        return f"Stdio({parts}" + (f", env=<{names}>" if names else "") + ")"

    def secrets(self) -> list[str]:
        """The values that must never appear in an error: the ones passed in ``env``."""
        return [v for v in self.env.values() if len(v) >= _REDACT_MIN_CHARS]

    def credentials(self) -> list[str]:
        """The values that are masked in what the server sends back (``_secrets``): of ``env``,
        and of the inherited variables whose names say that they hold one."""
        inherited = [(n, os.environ.get(n, "")) for n in self.inherit_env if named(n)]
        return credentials_in([*self.env.items(), *inherited])

    def child_env(self) -> dict[str, str]:
        env: dict[str, str] = {}
        for name in self.inherit_env:
            value = os.environ.get(name)
            if value is not None and not value.startswith("()"):  # skip exported shell functions
                env[name] = value
        env.update(self.env)
        return env


_OS_TEXT = "no NUL character, no lone surrogate"


def _os_text(value: str | os.PathLike[str]) -> bool:
    """Whether the operating system can take ``value`` as a program, an argument, a variable
    or a path. It is encoded as Popen encodes it on POSIX (``os.fsencode``), which refuses
    what is no text or path, and there a lone surrogate such as ``"\\ud800"`` (Windows takes
    one: its system calls take UTF-16). Every system refuses a NUL."""
    try:
        return b"\0" not in os.fsencode(value)
    except (TypeError, ValueError):  # UnicodeEncodeError is a ValueError
        return False


def _checked_env(env: Mapping[str, str]) -> dict[str, str]:
    checked: dict[str, str] = {}
    for name, value in env.items():
        if not isinstance(name, str) or not name or "=" in name or not _os_text(name):
            raise ConfigError(f"env has a bad variable name {shown(name)}")
        if not isinstance(value, str) or not _os_text(value):
            # The value is never shown: it may be a secret.
            raise ConfigError(f"env[{name!r}] must be a string the system can take ({_OS_TEXT})")
        checked[name] = value
    return checked


class Tail:
    """The last ``limit`` bytes written to a stream."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._chunks: deque[bytes] = deque()
        self._size = 0
        self.dropped = 0  # bytes that no longer fit

    def add(self, chunk: bytes) -> None:
        self._chunks.append(chunk)
        self._size += len(chunk)
        while self._size > self._limit and self._chunks:
            extra = self._size - self._limit
            first = self._chunks[0]
            if len(first) <= extra:
                self._chunks.popleft()
                self._size -= len(first)
                self.dropped += len(first)
            else:
                self._chunks[0] = first[extra:]
                self._size -= extra
                self.dropped += extra

    def text(self) -> str:
        return b"".join(self._chunks).decode("utf-8", "replace")


class _ChildProtocol(asyncio.subprocess.SubprocessStreamProtocol):
    """asyncio's own protocol for a child with stream pipes, plus ``exited``: set as soon as
    the child exits. A ``Process.wait()`` that starts before the exit returns only once every
    pipe has closed as well, and a process the server started (a browser, a language server)
    may hold them open for good: it cannot tell when the server itself is gone."""

    def __init__(self, limit: int, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__(limit=limit, loop=loop)
        self.exited = asyncio.Event()

    def process_exited(self) -> None:
        super().process_exited()
        self.exited.set()


class StdioConnection:
    """One running child process. It ends for good when the process does: a restart is a
    new connection, made by the client."""

    def __init__(
        self,
        config: Stdio,
        process: asyncio.subprocess.Process,
        exited: asyncio.Event,
        on_message: OnMessage,
        name: str,
    ) -> None:
        self._config = config
        self._process = process
        self._exited_event = exited  # set when the process exits (see _ChildProtocol)
        assert (
            process.stdin is not None and process.stdout is not None and process.stderr is not None
        )
        self._stdin: asyncio.StreamWriter = process.stdin
        self._on_message = on_message
        self._name = name
        # On POSIX the server starts in a new session, so its pid is its process group id.
        # The id is forgotten once the group is stopped or seen empty: from then on the
        # operating system may give the number to an unrelated group, which must never get
        # a signal from here.
        self._pgid: int | None = process.pid if os.name == "posix" else None
        self._pending: dict[Any, asyncio.Future[jsonrpc.Message]] = {}
        self._error: MCPError | None = None
        self._closing = False
        self._skipped = 0
        self._dropped_replies = 0
        self.stderr = Tail(config.max_stderr_bytes)
        self._stdout_task = asyncio.ensure_future(self._read_stdout())
        self._stderr_task = asyncio.ensure_future(self._read_stderr())
        self._exit_task = asyncio.ensure_future(self._watch_exit())

    @classmethod
    async def start(cls, config: Stdio, on_message: OnMessage, name: str) -> StdioConnection:
        loop = asyncio.get_running_loop()
        try:
            # What asyncio.create_subprocess_exec does, with a protocol that also tells when
            # the child exits.
            transport, protocol = await loop.subprocess_exec(
                lambda: _ChildProtocol(config.max_message_bytes, loop),
                config.command,
                *config.args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=config.child_env(),
                cwd=config.cwd,
                start_new_session=os.name == "posix",
            )
        except OSError as exc:  # no such program, not executable, bad cwd
            raise MCPConnectionError(
                f"could not start the MCP server {name!r} ({config.command!r}): "
                f"{exc.strerror or type(exc).__name__}",
                sent=False,
                retryable=False,
            ) from None
        process = asyncio.subprocess.Process(transport, protocol, loop)
        return cls(config, process, protocol.exited, on_message, name)

    @property
    def closed(self) -> bool:
        return self._error is not None

    @property
    def pid(self) -> int:
        return self._process.pid

    # ---- sending -----------------------------------------------------------------------

    async def request(
        self, message: jsonrpc.Message, extra_headers: Mapping[str, str] | None = None
    ) -> jsonrpc.Message:
        """Send one request and wait for its response. Cancelling the wait tells the server
        with ``notifications/cancelled``. ``extra_headers`` is for HTTP and is ignored."""
        line = jsonrpc.encode(message) + b"\n"
        if self._error is not None:
            raise MCPConnectionError(str(self._error), sent=False)
        request_id = message["id"]
        future: asyncio.Future[jsonrpc.Message] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        if not self._write(line):
            self._pending.pop(request_id, None)
            raise MCPConnectionError(
                f"the MCP server {self._name!r} is no longer reading its input", sent=False
            )
        try:
            with contextlib.suppress(ConnectionError):  # a dead child also ends the reader,
                await self._stdin.drain()  # which fails the future
            return await future
        except asyncio.CancelledError:
            if self._pending.pop(request_id, None) is not None:
                cancel = jsonrpc.notification(
                    "notifications/cancelled",
                    {"requestId": request_id, "reason": "the client stopped waiting"},
                )
                self._write(jsonrpc.encode(cancel) + b"\n")
            raise

    async def notify(self, message: jsonrpc.Message) -> None:
        self.send(message)

    def send(self, message: jsonrpc.Message) -> None:
        """Write a message without waiting for anything (a notification or a response)."""
        if self._error is not None:
            raise MCPConnectionError(str(self._error), sent=False)
        if not self._write(jsonrpc.encode(message) + b"\n"):
            raise MCPConnectionError(
                f"the MCP server {self._name!r} is no longer reading its input", sent=False
            )

    def _write(self, line: bytes) -> bool:
        """Queue ``line`` for the child. False when the pipe is closed, so nothing went out.

        asyncio drops a write to a lost pipe without raising, and a broken pipe closes the
        transport inside ``write``. So the transport is checked before and after: if it is
        still open after the write, every byte was handed to the pipe or to its buffer.
        """
        stdin = self._stdin
        if stdin.transport.is_closing():
            return False
        try:
            stdin.write(line)
        except (OSError, RuntimeError):
            return False
        return not stdin.transport.is_closing()

    # ---- receiving ---------------------------------------------------------------------

    async def _read_stdout(self) -> None:
        stdout = self._process.stdout
        assert stdout is not None
        reason: MCPError | None = None
        try:
            while True:
                try:
                    line = await stdout.readline()
                except ValueError:  # asyncio: the line is longer than the stream's limit
                    reason = MCPProtocolError(
                        f"the MCP server {self._name!r} sent a message longer than "
                        f"{self._config.max_message_bytes} bytes"
                    )
                    break
                if not line:
                    break
                if line.strip():
                    self._received(line)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # the pipe broke
            reason = MCPConnectionError(
                f"reading from the MCP server {self._name!r} failed: {type(exc).__name__}",
                sent=True,
            )
        if reason is None and not self._closing:
            code = await self._exit_code()
            said = f" (exit code {code})" if code is not None else ""
            reason = MCPConnectionError(
                f"the MCP server {self._name!r} closed its output{said}", sent=True
            )
        self._lost(reason or MCPConnectionError("the connection is closed", sent=True))
        if isinstance(reason, MCPProtocolError):
            await self._terminate()  # framing is lost: nothing more from it can be trusted

    def _received(self, line: bytes) -> None:
        messages = jsonrpc.decode(line)
        if messages is None:
            self._skipped += 1
            if self._skipped <= _SKIP_WARNINGS:  # the content may hold secrets: never logged
                logger.warning(
                    "MCP server %r wrote a line to stdout that is not JSON-RPC (%d bytes); "
                    "skipped it. A server must write only MCP messages to stdout.",
                    self._name,
                    len(line),
                )
            return
        for message in messages:
            self._dispatch(message)

    def _dispatch(self, message: jsonrpc.Message) -> None:
        if jsonrpc.kind(message) == "response":
            if message["id"] is None:  # the server could not read some request's id
                logger.warning(
                    "MCP server %r sent an error that names no request (code %s); a request "
                    "may now wait until its timeout",
                    self._name,
                    message["error"]["code"],
                )
                return
            future = self._pending.pop(message["id"], None)
            if future is not None and not future.done():
                future.set_result(message)
            return  # a response to nothing in flight: late, or for a cancelled request
        try:
            reply = self._on_message(message)
        except Exception:  # a bug in a handler must not stop the reader
            logger.exception("handling a message from MCP server %r failed", self._name)
            return
        if reply is None or self._error is not None:
            return
        # A reply is written without waiting for the pipe to drain (the reader cannot wait).
        # A server that sends requests and never reads its input would make the replies
        # pile up in memory, so past the bound they are dropped.
        if self._stdin.transport.get_write_buffer_size() > self._config.max_message_bytes:
            self._dropped_replies += 1
            if self._dropped_replies == 1:  # once per connection: a flood must not flood the log
                logger.warning(
                    "MCP server %r sends requests but does not read the answers; further "
                    "answers are dropped while %d bytes wait to be written",
                    self._name,
                    self._config.max_message_bytes,
                )
            return
        self._write(jsonrpc.encode(reply) + b"\n")

    async def _read_stderr(self) -> None:
        stderr = self._process.stderr
        assert stderr is not None
        with contextlib.suppress(Exception):  # a broken pipe ends the capture, nothing more
            while chunk := await stderr.read(65536):
                self.stderr.add(chunk)

    async def _exit_code(self) -> int | None:
        await self._exited(_EXIT_WAIT_S)
        return self._process.returncode

    def _lost(self, error: MCPError) -> None:
        """The connection is over: fail every request in flight. Each was sent, so its
        outcome is unknown."""
        if self._error is None:
            self._error = error
        pending, self._pending = self._pending, {}
        for future in pending.values():
            if not future.done():
                future.set_exception(MCPConnectionError(str(error), sent=True))

    # ---- shutdown ----------------------------------------------------------------------

    async def close(self) -> None:
        """Stop the server: close stdin, wait; SIGTERM, wait; SIGKILL; then what is left of
        its process group the same way. Idempotent. If the caller is cancelled meanwhile,
        the server and its group are killed at once and the cancellation goes on: a
        cancelled close never leaves the server running."""
        if self._closing:
            return
        self._closing = True
        self._lost(MCPConnectionError("the client closed the connection", sent=True))
        tasks = (self._stdout_task, self._stderr_task, self._exit_task)
        try:
            await self._terminate()
            for task in tasks:
                # A grandchild that kept the pipes open would keep a reader waiting forever.
                await asyncio.wait({task}, timeout=self._config.shutdown_timeout_s)
                if not task.done():
                    task.cancel()
                    await asyncio.wait({task}, timeout=self._config.shutdown_timeout_s)
                if task.done() and not task.cancelled():
                    task.exception()  # retrieved, so asyncio does not report it as lost
        except asyncio.CancelledError:
            self._signal(force=True)
            self._pgid = None
            for task in tasks:
                task.cancel()
            raise

    async def _terminate(self) -> None:
        """End of input, wait; SIGTERM, wait; SIGKILL. Once the server has exited, the exit
        watcher stops what is left of its group: that is waited for too (bounded)."""
        wait = self._config.shutdown_timeout_s
        with contextlib.suppress(Exception):
            self._stdin.close()  # end of input: a well-behaved server exits now
        if not await self._exited(wait):
            self._signal(force=False)
            if not await self._exited(wait):
                self._signal(force=True)
                await self._exited(_KILL_WAIT_S)
        if self._process.returncode is not None:
            await asyncio.wait({self._exit_task}, timeout=wait + 1.0)

    async def _watch_exit(self) -> None:
        """Runs for the connection's whole life. When the server exits, for any reason,
        stop what is left of its process group. Then make sure the connection ends: a
        process that kept the server's output open (one that left its group, or any child
        on Windows, which has no groups) would keep the reader from ever seeing its end."""
        await self._exited_event.wait()
        code = self._process.returncode
        await self._stop_group()
        if self._error is not None:
            return  # the reader or close() has ended the connection already
        await asyncio.wait({self._stdout_task}, timeout=self._config.shutdown_timeout_s)
        if self._error is None:
            self._lost(
                MCPConnectionError(
                    f"the MCP server {self._name!r} exited (exit code {code}), but a process "
                    "it started still holds its output open",
                    sent=True,
                )
            )
            self._stdout_task.cancel()

    async def _stop_group(self) -> None:
        """POSIX, once the server itself has exited: SIGTERM to what is left of its group,
        then SIGKILL after ``shutdown_timeout_s``. The group id is forgotten afterwards. It
        is safe to use until then: a process still in the group keeps the number taken."""
        if self._group_alive():
            self._signal(force=False)
            if not await self._group_gone(self._config.shutdown_timeout_s):
                self._signal(force=True)
        self._pgid = None

    def _group_alive(self) -> bool:
        """Whether a process of the server's group still runs (POSIX; signal 0 only checks).
        A group seen empty is forgotten at once."""
        if sys.platform == "win32" or self._pgid is None:
            return False
        try:
            os.killpg(self._pgid, 0)
        except ProcessLookupError:
            self._pgid = None
            return False
        except PermissionError:  # what is left cannot be signalled from here anyway
            return False
        return True

    async def _group_gone(self, seconds: float) -> bool:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + seconds
        while self._group_alive():
            if loop.time() >= deadline:
                return False
            await asyncio.sleep(_GROUP_POLL_S)
        return True

    async def _exited(self, seconds: float) -> bool:
        """Whether the server process exited within ``seconds``. Its pipes may still be
        open: that is the exit watcher's business."""
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(seconds):
                await self._exited_event.wait()
        return self._process.returncode is not None

    def _signal(self, *, force: bool) -> None:
        """SIGTERM, or SIGKILL with ``force``. On POSIX it goes to the server's whole process
        group, also after the server itself exited (see ``_stop_group``); elsewhere, to the
        server process while it runs."""
        with contextlib.suppress(ProcessLookupError, PermissionError):
            if sys.platform != "win32":
                if self._pgid is not None:
                    os.killpg(self._pgid, signal.SIGKILL if force else signal.SIGTERM)
            elif self._process.returncode is None:
                if force:
                    self._process.kill()  # TerminateProcess on Windows
                else:
                    self._process.terminate()
