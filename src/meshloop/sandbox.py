"""A sandbox for code the model wrote: each run is a new Docker container with nothing in it.

    from meshloop.sandbox import DockerSandbox, sandbox_tool

    sandbox = DockerSandbox(
        "python:3.13-slim@sha256:<digest>",  # the digest pins the image; pull it before you start
        memory="256m",
        timeout_s=20,
    )
    agent = Agent(..., tools=[sandbox_tool(sandbox)])

Never run such code in your own process, or with a shell tool: a page the agent read may have
written it. Each run here gets:

* **no network** (``--network none``), so it can fetch nothing and send nothing out;
* **a read-only file system**, with one small ``/tmp`` in memory where no file can be executed;
* **no privileges**: an unprivileged user, every Linux capability dropped, and no way to gain
  one (``no-new-privileges``); Docker's own seccomp filter stays on;
* **limits** on memory (swap included), processes, CPU and time;
* **none of your secrets**: no folder is mounted, no environment variable is passed, and the
  proxy settings Docker's client would add (with their password) are blanked;
* **a bounded answer**: what it prints past ``max_output_chars`` is read and thrown away.

The code goes in on standard input, never on the command line, so nothing in it can become an
option of ``docker``. The container is removed however the run ends: normally, on a timeout,
and when the run is cancelled. Only if this process is killed in the middle, or Docker itself
stops answering (which is logged, with the container's name), can one be left; every container has
the label ``meshloop.sandbox``, so
``docker ps -aq --filter label=meshloop.sandbox`` finds it.

**What it is not.** A container shares the host's kernel: a kernel bug can still let code out. For
code from strangers, run Docker with a stronger runtime (``runtime="runsc"``, gVisor), on a
machine that holds nothing else. Whoever may use Docker's socket is root on that machine, so
give it to no other tool. What the code prints is outside text: a stranger may have written it.

``import meshloop`` needs no Docker, and neither does this module until a run starts.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import os
import re
import secrets
from collections.abc import Coroutine, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from .errors import ConfigError, MeshloopError
from .tools import FunctionTool, Tool

logger = logging.getLogger("meshloop.sandbox")

T = TypeVar("T")

LABEL = "meshloop.sandbox"
_CHUNK = 64 * 1024
_REMOVE_S = 15.0  # how long removing a container may take before it is reported and left
_REMOVE_AGAIN_S = 0.2
_IMAGE = re.compile(r"[A-Za-z0-9][\w./:@-]*", re.ASCII)
_USER = re.compile(r"[1-9][0-9]*:[1-9][0-9]*")  # numbers, since a name can stand for root
_MEMORY = re.compile(r"[1-9][0-9]*[kmg]")
_RUNTIME = re.compile(r"[A-Za-z0-9][\w.-]*", re.ASCII)
# Docker's client copies the proxies of its own config file into each container, password
# included. An explicit empty value wins over that.
_BLANKED = tuple(
    spelled
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "ALL_PROXY", "NO_PROXY")
    for spelled in (name, name.lower())
)


class SandboxError(MeshloopError):
    """Docker could not run the code: the image is not there, or the daemon does not answer.
    The code itself did not run. (Code that fails is a ``SandboxResult``, not an error.)"""


@dataclass(frozen=True)
class SandboxResult:
    """What a run printed and how it ended. ``exit_code`` is None when it was stopped at its
    time limit; 137 usually means it went over its memory limit."""

    stdout: str
    stderr: str
    exit_code: int | None
    timed_out: bool = False
    truncated: bool = False  # it printed more than max_output_chars, and the rest is gone


class DockerSandbox:
    """Runs code in new Docker containers. One can serve many runs at once, and its settings
    are fixed once it is made: the model chooses the code, and nothing else."""

    def __init__(
        self,
        image: str,
        *,
        command: Sequence[str] = ("python", "-I", "-u", "-"),
        memory: str = "256m",
        cpus: float = 1.0,
        pids: int = 64,
        tmp_mb: int = 64,
        timeout_s: float = 30.0,
        max_output_chars: int = 10_000,
        user: str = "65534:65534",
        runtime: str | None = None,
        docker: str | Sequence[str] = "docker",
    ) -> None:
        """
        Args:
            image: the image to run, best pinned by its digest (``name@sha256:...``): a tag can
                point at another image tomorrow. It is never pulled here (``--pull never``), so
                pull it when you deploy.
            command: the program in the image that reads the code from standard input.
            memory: the most memory a run may use, ``/tmp`` included (``"256m"``). It gets no
                swap on top.
            cpus: the most CPU time a run may use, in processors.
            pids: the most processes and threads at once.
            tmp_mb: the size of ``/tmp``.
            timeout_s: how long a run may take, the container's start included.
            max_output_chars: how much of standard output, and of standard error, is kept.
            user: the numeric ``uid:gid`` the code runs as. Never root.
            runtime: another OCI runtime installed on the host, such as ``"runsc"``.
            docker: the client's command, for one that is not on the PATH (or ``"podman"``).
        """
        self.image = _shaped("image", image, _IMAGE, "an image name, such as 'python@sha256:...'")
        self.memory = _shaped("memory", memory, _MEMORY, "a number and k, m or g, such as '256m'")
        self.user = _shaped("user", user, _USER, "a numeric uid:gid that is not root's")
        if runtime is not None:
            _shaped("runtime", runtime, _RUNTIME, "a runtime's name, such as 'runsc'")
        self.runtime = runtime
        self.command = _command("command", command)
        self.docker = _command("docker", [docker] if isinstance(docker, str) else docker)
        self.cpus = _positive("cpus", cpus)
        self.timeout_s = _positive("timeout_s", timeout_s)
        self.pids = _count("pids", pids)
        self.tmp_mb = _count("tmp_mb", tmp_mb)
        self.max_output_chars = _count("max_output_chars", max_output_chars)

    def argv(self, name: str) -> list[str]:
        """The command that runs the container called ``name``."""
        runtime = [] if self.runtime is None else ["--runtime", self.runtime]
        blanked = [part for variable in _BLANKED for part in ("--env", f"{variable}=")]
        program, *arguments = self.command
        return [
            *self.docker,
            "run",
            "--rm",
            "--interactive",
            *("--name", name),
            *("--label", LABEL),
            *("--pull", "never"),
            *("--log-driver", "none"),  # or all it prints would also fill the host's disk
            *("--network", "none"),
            *("--ipc", "none"),
            "--read-only",
            *("--tmpfs", f"/tmp:rw,noexec,nosuid,nodev,size={self.tmp_mb}m,mode=1777"),
            *("--workdir", "/tmp"),
            *("--cap-drop", "ALL"),
            *("--security-opt", "no-new-privileges"),
            *("--user", self.user),
            *("--memory", self.memory),
            *("--memory-swap", self.memory),  # the two together: equal means no swap
            *("--pids-limit", str(self.pids)),
            *("--cpus", f"{self.cpus:g}"),
            *runtime,
            *blanked,
            *("--entrypoint", program),
            self.image,
            *arguments,
        ]

    async def run(self, code: str) -> SandboxResult:
        """Run ``code`` in a new container, and remove the container.

        ``SandboxError`` when Docker could not run it, ``ConfigError`` when there is no Docker
        client. Code that fails, prints too much or takes too long is a ``SandboxResult``."""
        name = f"meshloop-sandbox-{secrets.token_hex(8)}"
        run = _ContainerRun(self, name)
        try:
            result = await run.output(code.encode("utf-8", "backslashreplace"))
        except (FileNotFoundError, PermissionError) as exc:
            raise ConfigError(
                f"the sandbox needs Docker, and {self.docker[0]!r} cannot be run "
                f"({type(exc).__name__}). Install it, or pass docker= with the client's path."
            ) from exc
        finally:
            await _to_its_end(run.remove())
        if result.exit_code in _NOT_STARTED and result.stderr.startswith("docker: "):
            raise SandboxError(f"Docker could not run the code. {result.stderr[:500].strip()}")
        return result

    def __repr__(self) -> str:
        return f"DockerSandbox({self.image!r})"


class _ContainerRun:
    """One container, from its start until it is gone."""

    def __init__(self, sandbox: DockerSandbox, name: str) -> None:
        self.sandbox = sandbox
        self.name = name
        self.client: asyncio.subprocess.Process | None = None  # the running `docker run`
        self.no_docker = False
        self.no_daemon = False  # the client ended because it could not reach Docker's daemon

    async def output(self, code: bytes) -> SandboxResult:
        limit = self.sandbox.max_output_chars
        out, err = _Kept(limit), _Kept(limit)
        timed_out = False
        try:
            async with asyncio.timeout(self.sandbox.timeout_s):
                client = self.client = await self._docker(self.sandbox.argv(self.name))
                assert client.stdin and client.stdout and client.stderr  # all three are pipes
                async with asyncio.TaskGroup() as group:
                    group.create_task(_feed(client.stdin, code))
                    group.create_task(out.read(client.stdout))
                    group.create_task(err.read(client.stderr))
                await client.wait()
        except TimeoutError:
            timed_out = True
        except (FileNotFoundError, PermissionError):
            self.no_docker = True
            raise
        ended_with = None if timed_out or self.client is None else self.client.returncode
        self.no_daemon = ended_with in _NOT_STARTED and _is_unreachable(err.text)
        return SandboxResult(
            stdout=out.text,
            stderr=err.text,
            exit_code=ended_with,
            timed_out=timed_out,
            truncated=out.truncated or err.truncated,
        )

    async def remove(self) -> None:
        """Remove the container, whatever state the run is in. Never raises.

        After a normal end, ``--rm`` has done it and this finds nothing. After a timeout or a
        cancel, the client may still be creating the container, so "no such container" is not
        the end of it: this asks again until the client is done as well, and stops the client
        only then. A client stopped first could leave behind a container it had just made.

        When the client gave up because it could not reach the daemon, there is most likely no
        container. The daemon is asked once all the same, because code can print the client's
        message. If that request cannot reach it either, this does not wait for it to come back.
        It names the container in the log: the daemon may have gone away just after making it."""
        if self.no_docker:
            return
        problem = "Docker did not answer"
        try:
            async with asyncio.timeout(_REMOVE_S):
                while True:
                    ended = self.client is not None and self.client.returncode is not None
                    problem = await self._remove_once()
                    if not problem or (ended and problem == _MISSING):
                        return
                    if self.no_daemon and _is_unreachable(problem):
                        logger.warning(
                            "Docker could not be reached, so the sandbox's container %s was most "
                            "likely never made. If Docker had just made it, this removes it once "
                            "Docker answers: docker rm -f %s",
                            self.name,
                            self.name,
                        )
                        return
                    if self.client is None and problem == _MISSING:
                        return  # the client never started, or was stopped as it did
                    await asyncio.sleep(_REMOVE_AGAIN_S)
        except (OSError, TimeoutError) as exc:
            problem = problem or type(exc).__name__
        finally:
            await self._stop_client()
        logger.error(
            "the sandbox's container %s could not be removed (%s) and may still run: "
            "docker rm -f %s",
            self.name,
            problem,
            self.name,
        )

    async def _remove_once(self) -> str:
        """Ask Docker once. "" when the container is gone, else why it may not be."""
        client = await self._docker([*self.sandbox.docker, "rm", "--force", self.name])
        try:
            stdout, stderr = await client.communicate()
        finally:
            if client.returncode is None:
                client.kill()
        error = stderr.decode(errors="replace").strip()
        if self.name.encode() in stdout or "already in progress" in error:
            return ""
        return _MISSING if client.returncode == 0 or _MISSING in error.lower() else error[:200]

    async def _stop_client(self) -> None:
        client = self.client
        if client is None or client.returncode is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            client.kill()
        await client.wait()

    async def _docker(self, argv: Sequence[str]) -> asyncio.subprocess.Process:
        pipe = asyncio.subprocess.PIPE
        return await asyncio.create_subprocess_exec(
            *argv,
            stdin=pipe,
            stdout=pipe,
            stderr=pipe,
            # A Ctrl-C in the terminal must reach this process alone: it removes the container.
            start_new_session=os.name == "posix",
        )


_MISSING = "no such container"
# Docker's own exit codes for "could not start it", which code can use as well.
_NOT_STARTED = (125, 126, 127)
_UNREACHABLE = re.compile(
    r"(?:cannot|failed to|trying to) connect to the docker|error during connect", re.IGNORECASE
)


def _is_unreachable(error: str) -> bool:
    """Whether Docker's client says it could not reach the daemon: it is down, or this user may
    not use its socket."""
    return _UNREACHABLE.search(error) is not None


class _Kept:
    """The start of a stream: the rest is read, so the code does not block, and dropped."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._bytes = bytearray()
        self._dropped = False

    async def read(self, stream: asyncio.StreamReader) -> None:
        most = self._limit * 4  # a character takes at most 4 bytes
        while chunk := await stream.read(_CHUNK):
            room = most - len(self._bytes)
            self._bytes += chunk[:room]
            self._dropped = self._dropped or len(chunk) > room

    @property
    def _decoded(self) -> str:
        return self._bytes.decode("utf-8", "replace")

    @property
    def text(self) -> str:
        return self._decoded[: self._limit]

    @property
    def truncated(self) -> bool:
        return self._dropped or len(self._decoded) > self._limit


async def _feed(stdin: asyncio.StreamWriter, code: bytes) -> None:
    with contextlib.suppress(ConnectionError):  # it ended before it read all of the code
        stdin.write(code)
        await stdin.drain()
    stdin.close()


async def _to_its_end(work: Coroutine[Any, Any, T]) -> T:
    """``work``'s result, waited for even while this task is being cancelled: the cancel is
    raised once it is done. ``work`` must bound its own time."""
    task = asyncio.ensure_future(work)
    cancelled: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancelled = exc
    if cancelled is not None:
        raise cancelled
    return task.result()


# ---- The tool ------------------------------------------------------------------------------


def sandbox_tool(
    sandbox: DockerSandbox,
    *,
    name: str = "run_python",
    description: str = (
        "Run a Python program and read what it prints. It has the standard library, no network, "
        "and no files but an empty /tmp. Nothing is kept from one run to the next."
    ),
    requires_approval: bool = False,
) -> Tool:
    """A tool that runs the code the model writes in ``sandbox``.

    It is read-only to the agent (no ``side_effect``): nothing it does can outlive the
    container, so a call that a crash cut off simply runs again. Say in ``description`` which
    language and packages your image has."""

    async def run_code(code: str) -> str:
        return _as_text(await sandbox.run(code), sandbox)

    return FunctionTool(
        run_code,
        name=name,
        description=description,
        requires_approval=requires_approval,
        # Longer than the sandbox's own limit, whose answer says what the code printed.
        timeout_s=sandbox.timeout_s + _REMOVE_S + 5,
        max_output_chars=2 * sandbox.max_output_chars + 500,
    )


def _as_text(result: SandboxResult, sandbox: DockerSandbox) -> str:
    if result.timed_out:
        ended = f"stopped: it did not finish within {sandbox.timeout_s:g} seconds"
    elif result.exit_code == 137:
        ended = f"exit code 137: it was killed, most likely over its {sandbox.memory} of memory"
    else:
        ended = f"exit code {result.exit_code}"
    parts = [ended]
    for title, text in (("stdout", result.stdout), ("stderr", result.stderr)):
        if text:
            parts.append(f"{title}:\n{text.rstrip()}")
    if result.truncated:
        parts.append(f"[only the first {sandbox.max_output_chars} characters of each are kept]")
    return "\n\n".join(parts)


# ---- Settings ------------------------------------------------------------------------------


def _shaped(setting: str, value: object, shape: re.Pattern[str], what: str) -> str:
    """``value`` when it has the expected shape. Each becomes part of a command line, where a
    value such as ``--privileged`` would be an option."""
    if not isinstance(value, str) or not shape.fullmatch(value):
        raise ConfigError(f"{setting} must be {what}, not {value!r}")
    return value


def _command(setting: str, command: Sequence[str]) -> tuple[str, ...]:
    parts = () if isinstance(command, str) else tuple(command)
    if not parts or not all(isinstance(part, str) and part for part in parts):
        raise ConfigError(f"{setting} must be a list of words, the program first, not {command!r}")
    if parts[0].startswith("-"):
        raise ConfigError(f"{setting} must start with a program, not {parts[0]!r}")
    return parts


def _positive(setting: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{setting} must be a number, not {value!r}")
    if not (math.isfinite(value) and value > 0):
        raise ConfigError(f"{setting} must be a positive number, not {value!r}")
    return float(value)


def _count(setting: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{setting} must be a whole number of 1 or more, not {value!r}")
    return value


__all__ = ["DockerSandbox", "SandboxError", "SandboxResult", "sandbox_tool"]
