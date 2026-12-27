"""meshloop.sandbox: model-written code in a Docker container.

Docker is played by FAKE below, a program that records each command line it gets and acts as the
real client would. So these tests check the exact command, the pipes, the limits and the
clean-up, and need no Docker. The tests at the end run real containers, and only when
MESHLOOP_DOCKER_TESTS=1 asks for them, as the security workflow's sandbox job does.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

import meshloop
from meshloop import Agent, ConfigError, StopReason, ToolContext, ToolFinished
from meshloop.sandbox import DockerSandbox, SandboxError, SandboxResult, _Kept, sandbox_tool
from meshloop.testing import FakeLLM, call, calls, reply

BOXED = (
    "the sandbox asks Docker for a new container with no network, no privileges, a read-only root "
    "and limits, and removes it after a normal end, a timeout and a cancel (checked with a stand-in "
    "for Docker)"
)
HELD = (
    "in a real container, code from the sandbox has no network, no root, no writes outside /tmp and "
    "no more memory, processes and time than its limits, and no container is left"
)
IMAGE = "python:3.13-slim@sha256:" + "a" * 64

FAKE = """
import json, os, pathlib, subprocess, sys, time
here, mode = pathlib.Path(sys.argv[1]), sys.argv[2]
argv = sys.argv[3:]
with (here / "argv.jsonl").open("a") as log:
    log.write(json.dumps(argv) + "\\n")
box = here / "container"
no_daemon = {
    "daemon-down": "Cannot connect to the Docker daemon at unix:///x.sock. Is the docker daemon running?",
    "daemon-lost": "Cannot connect to the Docker daemon at unix:///x.sock. Is the docker daemon running?",
    "not-allowed": "permission denied while trying to connect to the Docker daemon socket at unix:///x.sock",
}.get(mode)

for stream in (sys.stdout, sys.stderr):  # Docker passes bytes on: not Windows' code page
    stream.reconfigure(encoding="utf-8", newline="")

def say(text, stream=sys.stdout):
    stream.write(text)
    stream.flush()

if mode == "daemon-lost" and argv[0] == "run":  # it made the container, then went away
    box.write_text("created")
if no_daemon and argv[0] == "run":
    say(f"docker: {no_daemon}\\n", sys.stderr); sys.exit(126 if mode == "not-allowed" else 125)
if no_daemon:
    say(no_daemon + "\\n", sys.stderr); sys.exit(1)
if argv[0] == "rm":
    name = argv[-1]
    if mode in ("never-removed", "pretends"):
        say("Error response from daemon: permission denied", sys.stderr); sys.exit(1)
    if mode == "rm-hangs":
        time.sleep(60)
    if not box.exists():
        say(f"Error response from daemon: No such container: {name}", sys.stderr); sys.exit(1)
    box.unlink(); say(name + "\\n"); sys.exit(0)

if mode == "slow-to-create":  # Docker's daemon makes the container, also when its client is gone
    make = f"import pathlib, time; time.sleep(0.6); pathlib.Path({str(box)!r}).write_text('')"
    none = subprocess.DEVNULL
    subprocess.Popen(
        [sys.executable, "-I", "-c", make],
        stdin=none, stdout=none, stderr=none, start_new_session=True,
    )
    while not box.exists():
        time.sleep(0.02)
else:
    box.write_text("running")
if mode == "no-image":
    box.unlink(); say("docker: Error response from daemon: No such image: x\\n", sys.stderr); sys.exit(125)
if mode == "pretends":
    say("docker: Cannot connect to the Docker daemon", sys.stderr); sys.exit(125)
if mode == "early-exit":
    box.unlink(); sys.exit(3)
code = sys.stdin.buffer.read()
if mode in ("hangs", "slow-to-create", "never-removed", "rm-hangs"):
    say("partial")
    while box.exists():  # until someone removes the container
        time.sleep(0.02)
    sys.exit(137)
if mode == "flood":
    for _ in range(300):
        say("\\u00e9" * 10_000)
elif mode == "exits":
    say("boom", sys.stderr); box.unlink(); sys.exit(int(code))
else:
    say(json.dumps({"code": code.decode(), "size": len(code)})); say("warn", sys.stderr)
box.unlink()
"""


class Docker:
    """The fake client, and what it was asked."""

    def __init__(self, folder: Path, mode: str) -> None:
        self.folder = folder
        (folder / "docker.py").write_text(FAKE)
        self.command = [sys.executable, "-I", str(folder / "docker.py"), str(folder), mode]

    @property
    def asked(self) -> list[list[str]]:
        log = self.folder / "argv.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    @property
    def container_left(self) -> bool:
        return (self.folder / "container").exists()


@pytest.fixture
def docker(tmp_path):
    return lambda mode="echo": Docker(tmp_path, mode)


async def run(sandbox: DockerSandbox, code: str = "print(1)") -> SandboxResult:
    async with asyncio.timeout(40):
        return await sandbox.run(code)


@pytest.mark.proof(BOXED)
@pytest.mark.asyncio
async def test_the_exact_command_that_runs_the_code(docker):
    """L-S3: every restriction is one option of this command line, so the whole line is pinned: a flag that is dropped or changed fails here. The code is on standard input, and nowhere in the command."""
    fake = docker()
    code = "--privileged; print('hi')"
    result = await run(DockerSandbox(IMAGE, docker=fake.command), code)
    assert json.loads(result.stdout) == {"code": code, "size": len(code)}
    assert (result.stderr, result.exit_code) == ("warn", 0)
    assert not result.timed_out and not result.truncated
    ran, removed = fake.asked
    name = ran[ran.index("--name") + 1]
    assert name.startswith("meshloop-sandbox-") and len(name) > 30
    # fmt: off
    assert ran == [
        "run", "--rm", "--interactive",
        "--name", name,
        "--label", "meshloop.sandbox",
        "--pull", "never",
        "--log-driver", "none",
        "--network", "none",
        "--ipc", "none",
        "--read-only",
        "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777",
        "--workdir", "/tmp",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--user", "65534:65534",
        "--memory", "256m", "--memory-swap", "256m",
        "--pids-limit", "64",
        "--cpus", "1",
        "--env", "HTTP_PROXY=", "--env", "http_proxy=",
        "--env", "HTTPS_PROXY=", "--env", "https_proxy=",
        "--env", "FTP_PROXY=", "--env", "ftp_proxy=",
        "--env", "ALL_PROXY=", "--env", "all_proxy=",
        "--env", "NO_PROXY=", "--env", "no_proxy=",
        "--entrypoint", "python",
        IMAGE,
        "-I", "-u", "-",
    ]
    # fmt: on
    assert removed == ["rm", "--force", name]


def test_the_settings_reach_the_command():
    sandbox = DockerSandbox(
        "node:24", command=["node", "-"], memory="1g", cpus=0.5, pids=8, tmp_mb=16,
        user="1000:1000", runtime="runsc", docker=["sudo", "docker"],
    )  # fmt: skip
    argv = sandbox.argv("n")
    assert argv[:3] == ["sudo", "docker", "run"]
    assert argv[-4:] == ["--entrypoint", "node", "node:24", "-"]
    pairs = set(itertools.pairwise(argv))
    assert {
        ("--memory", "1g"), ("--memory-swap", "1g"), ("--cpus", "0.5"), ("--pids-limit", "8"),
        ("--user", "1000:1000"), ("--runtime", "runsc"),
        ("--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777"),
    } <= pairs  # fmt: skip


@pytest.mark.parametrize(
    "settings",
    [
        {"image": "--privileged"}, {"image": "a b"}, {"image": ""},
        {"user": "0:0"}, {"user": "root"}, {"user": "1000:0"}, {"user": "1000"},
        {"memory": "lots"}, {"memory": "0m"}, {"memory": 256},
        {"runtime": "--x"}, {"command": "python -"}, {"command": []}, {"command": ["-c"]},
        {"docker": []}, {"cpus": 0}, {"cpus": float("nan")}, {"cpus": True}, {"timeout_s": -1},
        {"timeout_s": float("inf")}, {"pids": 0}, {"pids": 1.5}, {"tmp_mb": 0}, {"max_output_chars": 0},
    ],
    ids=str,
)  # fmt: skip
def test_a_setting_that_would_open_the_box_is_refused(settings):
    """Each setting becomes part of a command line, where "--privileged" as an image is an option, and a limit of 0 means none."""
    with pytest.raises(ConfigError):
        DockerSandbox(**{"image": IMAGE, **settings})


@pytest.mark.asyncio
async def test_code_that_fails_is_a_result(docker):
    result = await run(DockerSandbox(IMAGE, docker=docker("exits").command), "3")
    assert result == SandboxResult(stdout="", stderr="boom", exit_code=3)


@pytest.mark.asyncio
async def test_code_that_exits_with_dockers_own_codes_is_still_a_result(docker):
    """125 is what Docker's client returns when it could not start the container, and any program may return it too."""
    result = await run(DockerSandbox(IMAGE, docker=docker("exits").command), "125")
    assert result.exit_code == 125 and result.stderr == "boom"


@pytest.mark.asyncio
async def test_a_container_that_reads_nothing_does_not_break_the_run(docker):
    """It ends before it has read a megabyte of code: the broken pipe is no error of ours."""
    result = await run(DockerSandbox(IMAGE, docker=docker("early-exit").command), "#" * 1_000_000)
    assert result.exit_code == 3


@pytest.mark.asyncio
async def test_a_flood_of_output_is_read_and_dropped(docker):
    """Six megabytes come out, and 100 characters are kept: the memory of this process is not the code's to fill, and a full pipe must not hang it."""
    result = await run(DockerSandbox(IMAGE, docker=docker("flood").command, max_output_chars=100))
    assert result.stdout == "é" * 100
    assert result.truncated and result.exit_code == 0

    stream = asyncio.StreamReader()
    stream.feed_data(b"x" * 1_000_000)
    stream.feed_eof()
    kept = _Kept(100)
    await kept.read(stream)
    assert len(kept._bytes) == 400  # what stays in memory, not only what is shown
    assert kept.truncated


@pytest.mark.proof(BOXED)
@pytest.mark.parametrize("mode", ["hangs", "slow-to-create"])
@pytest.mark.asyncio
async def test_a_run_past_its_time_is_stopped_and_its_container_removed(docker, mode):
    """The container is removed, not only the client stopped: stopping the client leaves the code running. When the time ran out before the container existed, "no such container" is not taken for an answer, and it is removed once it is there."""
    fake = docker(mode)
    limit = 3.0 if mode == "hangs" else 0.3
    result = await run(DockerSandbox(IMAGE, docker=fake.command, timeout_s=limit))
    assert result.timed_out and result.exit_code is None
    if mode == "hangs":
        assert result.stdout == "partial"
    else:
        await asyncio.sleep(1.0)  # longer than Docker takes to make the container
    assert not fake.container_left
    assert [argv[0] for argv in fake.asked].count("run") == 1


@pytest.mark.proof(BOXED)
@pytest.mark.asyncio
async def test_a_cancelled_run_removes_its_container_first(docker):
    """Cancelling the agent's run, however often, must not leave the code running: the cancel goes through once the container is gone. It is cancelled all the while, so some of the cancels land in the middle of the removal."""
    fake = docker("hangs")
    task = asyncio.create_task(DockerSandbox(IMAGE, docker=fake.command).run("x"))
    async with asyncio.timeout(30):
        while not fake.container_left:  # noqa: ASYNC110  (another process makes it)
            await asyncio.sleep(0.02)
        while not task.done():
            task.cancel()
            await asyncio.sleep(0.01)
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not fake.container_left


@pytest.mark.parametrize("mode", ["daemon-down", "not-allowed"])
@pytest.mark.asyncio
async def test_a_daemon_that_cannot_be_reached_is_an_error_at_once(docker, mode, caplog):
    """There is nothing to wait for: it took 15 seconds a call, and then an ERROR said that a container could not be removed. The daemon can also go away just after it made the container, and Docker's client then says the same, so one WARNING names the container that may be there."""
    fake = docker(mode)
    began = time.monotonic()
    with pytest.raises(SandboxError, match="connect to the Docker daemon"):
        await run(DockerSandbox(IMAGE, docker=fake.command))
    assert time.monotonic() - began < 10
    assert [argv[0] for argv in fake.asked] == ["run", "rm"]
    name = fake.asked[1][-1]
    [line] = [r for r in caplog.records if r.name == "meshloop.sandbox"]
    assert line.levelno == logging.WARNING
    assert line.getMessage().endswith(f"docker rm -f {name}")


@pytest.mark.asyncio
async def test_a_container_made_just_before_the_daemon_went_away_is_named(docker, caplog):
    """Docker's client creates a container and starts it in two requests, so "cannot connect" does not prove that nothing was made. The container stays, and nothing said so."""
    fake = docker("daemon-lost")
    with pytest.raises(SandboxError, match="connect to the Docker daemon"):
        await run(DockerSandbox(IMAGE, docker=fake.command))
    assert fake.container_left
    [line] = [r for r in caplog.records if r.name == "meshloop.sandbox"]
    assert line.getMessage().endswith(f"docker rm -f {fake.asked[1][-1]}")


@pytest.mark.asyncio
async def test_code_that_prints_dockers_message_keeps_no_container(docker, caplog, monkeypatch):
    """The message is on the code's own output, so it is not proof: a removal that fails for another reason is still reported."""
    monkeypatch.setattr("meshloop.sandbox._REMOVE_S", 1.0)
    with pytest.raises(SandboxError):
        await run(DockerSandbox(IMAGE, docker=docker("pretends").command))
    [line] = [r for r in caplog.records if r.name == "meshloop.sandbox"]
    assert "docker rm -f" in line.getMessage()


@pytest.mark.parametrize("mode", ["never-removed", "rm-hangs"])
@pytest.mark.asyncio
async def test_a_container_that_cannot_be_removed_is_reported(docker, mode, caplog, monkeypatch):
    """The run still ends, in bounded time, and the log tells the operator which container to remove."""
    monkeypatch.setattr("meshloop.sandbox._REMOVE_S", 1.0)
    fake = docker(mode)
    result = await run(DockerSandbox(IMAGE, docker=fake.command, timeout_s=0.5))
    assert result.timed_out
    [line] = [r for r in caplog.records if r.name == "meshloop.sandbox"]
    assert line.levelno == logging.ERROR
    assert re.search(r"container (meshloop-sandbox-\w+) .*docker rm -f \1$", line.getMessage())


@pytest.mark.asyncio
async def test_docker_that_cannot_run_the_code_is_an_error_not_a_result(docker, tmp_path):
    """An image that was never pulled, or no Docker at all, says nothing about the code."""
    with pytest.raises(SandboxError, match="No such image: x"):
        await run(DockerSandbox(IMAGE, docker=docker("no-image").command))
    with pytest.raises(ConfigError, match="the sandbox needs Docker"):
        await run(DockerSandbox(IMAGE, docker=str(tmp_path / "nowhere")))


@pytest.mark.asyncio
async def test_the_tool_runs_the_models_code(docker):
    """The whole path: the model writes code, the tool runs it, and the model reads what it printed. It is read-only to the agent, so no approval and no tool_started."""
    box = sandbox_tool(DockerSandbox(IMAGE, docker=docker().command))
    assert box.name == "run_python" and not box.side_effect and not box.requires_approval
    assert list(box.parameters["properties"]) == ["code"]
    llm = FakeLLM(calls(call("run_python", {"code": "print(6*7)"})), reply("42"))
    async with asyncio.timeout(40):
        result = await Agent("fake", provider=llm, tools=[box]).arun("6*7?")
    assert result.stop_reason is StopReason.ANSWER
    [finished] = [e for e in result.events if isinstance(e, ToolFinished)]
    assert finished.error is None
    assert finished.output == (
        'exit code 0\n\nstdout:\n{"code": "print(6*7)", "size": 10}\n\nstderr:\nwarn'
    )


@pytest.mark.parametrize(
    ("result", "says"),
    [
        (SandboxResult("", "", None, timed_out=True), "did not finish within 2 seconds"),
        (SandboxResult("", "", 137), "most likely over its 256m of memory"),
        (SandboxResult("a", "", 0, truncated=True), "only the first 10000 characters"),
    ],
)
@pytest.mark.asyncio
async def test_the_tool_tells_the_model_why_a_run_ended(result, says, monkeypatch):
    sandbox = DockerSandbox(IMAGE, timeout_s=2)

    async def ended(self, code):
        return result

    monkeypatch.setattr(DockerSandbox, "run", ended)
    ctx = ToolContext(run_id="r", call_id="c", turn=1, idempotency_key="k")
    assert says in await sandbox_tool(sandbox).invoke({"code": "x"}, ctx)


def test_meshloop_itself_does_not_load_the_sandbox():
    """The core works on a machine without Docker, and the sandbox can be imported there."""
    code = "import sys, meshloop; assert 'meshloop.sandbox' not in sys.modules; import meshloop.sandbox"
    env = {**os.environ, "PYTHONPATH": str(Path(meshloop.__file__).parents[1]), "PATH": ""}
    subprocess.run([sys.executable, "-c", code], check=True, env=env, timeout=60)


# ---- Real containers -----------------------------------------------------------------------

real = pytest.mark.skipif(
    os.environ.get("MESHLOOP_DOCKER_TESTS") != "1",
    reason="starts real containers: set MESHLOOP_DOCKER_TESTS=1 and MESHLOOP_DOCKER_IMAGE",
)

ESCAPES = {
    "who am I": ("import os; print(os.getuid(), os.getgid())", "65534 65534"),
    "the network": (
        "import socket\ntry: socket.create_connection(('1.1.1.1', 53), 3)\n"
        "except OSError: print('no network')",
        "no network",
    ),
    "the file system": (
        "try: open('/etc/x', 'w')\nexcept OSError as e: print(e.errno in (13, 30))",
        "True",
    ),
    "a full /tmp": (
        "import os\nf = open('/tmp/x', 'wb')\n"
        "try:\n  for _ in range(80): f.write(bytes(1 << 20)); f.flush()\n"
        "except OSError as e: print(e.errno == 28, flush=True); os._exit(0)",
        "True",
    ),
    "capabilities": (
        "print([l.split()[1] for l in open('/proc/self/status') if l.startswith('CapEff')][0].strip('0') or 'none')",
        "none",
    ),
    "new privileges": (
        "print([l.split()[1] for l in open('/proc/self/status') if l.startswith('NoNewPrivs')][0])",
        "1",
    ),
    "a fork bomb": (
        "import os, time\nn = 0\ntry:\n  while n < 500:\n    if os.fork() == 0: time.sleep(5); os._exit(0)\n"
        "    n += 1\nexcept OSError: print(n < 64)",
        "True",
    ),
    "the environment": ("import os; print('MESHLOOP_CANARY' in os.environ)", "False"),
}


@real
@pytest.mark.proof(HELD, env="docker")  # the security workflow's sandbox job proves it
@pytest.mark.asyncio
async def test_a_real_container_holds(monkeypatch):
    """The escape tests, in one test so that the image and the limits are set once: each probe tries what the sandbox forbids, and prints that it failed. Then a loop is stopped in time, a run over its memory is killed, and no container is left."""
    monkeypatch.setenv("MESHLOOP_CANARY", "x")
    sandbox = DockerSandbox(os.environ["MESHLOOP_DOCKER_IMAGE"], memory="128m", timeout_s=20)
    for what, (code, expected) in ESCAPES.items():
        result = await run(sandbox, code)
        assert (result.stdout.strip(), result.exit_code) == (expected, 0), (what, result)
    assert (await run(sandbox, "x = b'x' * (512 << 20)")).exit_code == 137
    quick = DockerSandbox(sandbox.image, timeout_s=3)
    began = time.monotonic()
    result = await run(quick, "print('on', flush=True)\nwhile True: pass")
    assert result.timed_out and time.monotonic() - began < 13
    left = subprocess.run(  # noqa: ASYNC221
        ["docker", "ps", "-aq", "--filter", "label=meshloop.sandbox"],
        capture_output=True, text=True, timeout=30, check=True,
    )  # fmt: skip
    assert left.stdout.strip() == ""
