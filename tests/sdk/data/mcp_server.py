"""A small MCP server for meshloop's tests: stdio, the standard library only, both eras.

    python mcp_server.py [--era dual|modern|legacy] [--log FILE] [fault flags...]

By default it is an honest dual-era server, like the official SDK's: a first
``server/discover`` makes the process modern (2026-07-28), a first ``initialize`` makes it
legacy. Each fault flag makes it misbehave in one way a real server can: crash on, ignore
or refuse the discovery probe; write junk to stdout; flood stderr; ignore SIGTERM or the
end of its input; page its tool list; refuse to start.

Every side effect is appended to ``--log`` as one JSON line, so a test can count how many
times a tool really ran, and see each call's ``_meta``. A start is logged too, with the pid.

``tool_list()`` and ``run_tool()`` are pure, so the Streamable HTTP fake in test_mcp.py
serves the same tools.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from typing import Any

MODERN = ["2026-07-28"]
LEGACY = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]
SERVER_INFO = {"name": "meshloop-test-server", "version": "1.0"}
SERVER_INFO_KEY = "io.modelcontextprotocol/serverInfo"
VERSION_KEY = "io.modelcontextprotocol/protocolVersion"
CAPABILITIES_KEY = "io.modelcontextprotocol/clientCapabilities"
SUBSCRIPTION_KEY = "io.modelcontextprotocol/subscriptionId"


def _schema(**properties: Any) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": sorted(properties)}


def tool_list() -> list[dict[str, Any]]:
    read_only = {"readOnlyHint": True}
    return [
        {
            "name": "echo",
            "description": "Return the text unchanged.",
            "inputSchema": _schema(text={"type": "string"}),
            "annotations": read_only,
        },
        {
            "name": "add",
            "title": "Adder",
            "description": "Add two integers.",
            "inputSchema": _schema(a={"type": "integer"}, b={"type": "integer"}),
            "outputSchema": _schema(sum={"type": "integer"}),
            "annotations": read_only,
        },
        {
            "name": "send_email",
            "description": "Send an email.",
            "inputSchema": _schema(to={"type": "string"}, body={"type": "string"}),
            "annotations": {"destructiveHint": False, "idempotentHint": True},
        },
        {
            "name": "delete_file",
            "description": "Delete a file.",
            "inputSchema": _schema(path={"type": "string"}),
            "annotations": {"destructiveHint": True},
        },
        {
            "name": "slow",
            "description": "Wait the given seconds, then answer.",
            "inputSchema": _schema(seconds={"type": "number"}),
            "annotations": read_only,
        },
        {
            "name": "slow_write",
            "description": "Record a write, then wait the given seconds.",
            "inputSchema": _schema(seconds={"type": "number"}),
            "annotations": {"destructiveHint": False},
        },
        {
            "name": "crash",
            "description": "Record a write, then exit before answering.",
            "inputSchema": {"type": "object"},
            "annotations": {"destructiveHint": False},
        },
        {
            "name": "media",
            "description": "Return one content block of every type.",
            "inputSchema": {"type": "object"},
            "annotations": read_only,
        },
        {
            "name": "fail",
            "description": "Report a failure.",
            "inputSchema": {"type": "object"},
            "annotations": read_only,
        },
        {
            "name": "raw",
            "description": "Write the given lines to stdout, then answer with the given result.",
            "inputSchema": {"type": "object"},
            "annotations": read_only,
        },
        {
            "name": "admin.list",
            "description": "A tool whose MCP name has a dot.",
            "inputSchema": {"type": "object"},
            "annotations": read_only,
        },
        {
            "name": "change",
            "description": "Announce that the tool list changed.",
            "inputSchema": {"type": "object"},
            "annotations": read_only,
        },
        {
            "name": "ask",
            "description": "Ask the client two questions first (legacy only).",
            "inputSchema": {"type": "object"},
            "annotations": read_only,
        },
        {
            "name": "score",
            "description": "Record a write, then answer with NaN, as Python's json writes it.",
            "inputSchema": {"type": "object"},
            "annotations": {"destructiveHint": False},
        },
        {
            "name": "flood",
            "description": "Send many pings without reading the answers, then answer.",
            "inputSchema": _schema(count={"type": "integer"}, seconds={"type": "number"}),
            "annotations": read_only,
        },
    ]


def run_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """The result of the tools that need no process tricks."""
    if name == "echo":
        return {"content": [{"type": "text", "text": str(args.get("text"))}]}
    if name == "add":
        total = args["a"] + args["b"]
        return {
            "content": [{"type": "text", "text": json.dumps({"sum": total})}],
            "structuredContent": {"sum": total},
        }
    if name == "send_email":
        return {"content": [{"type": "text", "text": f"Sent to {args.get('to')}."}]}
    if name == "delete_file":
        return {"content": [{"type": "text", "text": f"Deleted {args.get('path')}."}]}
    if name == "media":
        return {
            "content": [
                {"type": "text", "text": "Here is everything."},
                {"type": "image", "data": "aGVsbG8gd29ybGQh", "mimeType": "image/png"},
                {"type": "audio", "data": "AAAA", "mimeType": "audio/wav"},
                {
                    "type": "resource_link",
                    "uri": "file:///notes.md",
                    "name": "notes.md",
                    "mimeType": "text/markdown",
                    "description": "The notes.",
                },
                {"type": "resource", "resource": {"uri": "file:///a.txt", "text": "alpha"}},
                {
                    "type": "resource",
                    "resource": {
                        "uri": "file:///b.bin",
                        "mimeType": "application/zip",
                        "blob": "AAAAAAAA",
                    },
                },
            ]
        }
    if name == "fail":
        return {"content": [{"type": "text", "text": "The disk is full."}], "isError": True}
    if name == "admin.list":
        return {"content": [{"type": "text", "text": "listed"}]}
    return {"content": [{"type": "text", "text": f"Unknown tool: {name}"}], "isError": True}


class Server:
    def __init__(self, options: argparse.Namespace) -> None:
        self.options = options
        self.era: str | None = "modern" if options.era == "modern" else None
        if options.era == "legacy":
            self.era = None  # becomes legacy at initialize
        self.initialized = False
        self.out_lock = threading.Lock()
        self.cancelled: dict[Any, threading.Event] = {}
        self.answers: dict[Any, Any] = {}
        self.answered = threading.Condition()
        self.subscription: Any = None
        self.tools = tool_list()
        self.load_tools()

    def load_tools(self) -> None:
        if self.options.tools:
            with open(self.options.tools) as file:
                self.tools = json.load(file)

    # ---- output ------------------------------------------------------------------------

    def write(self, message: dict[str, Any]) -> None:
        with self.out_lock:
            if self.options.noise:
                sys.stdout.buffer.write(b"this line is not JSON-RPC\n")
            sys.stdout.buffer.write(json.dumps(message).encode() + b"\n")
            sys.stdout.buffer.flush()

    def write_raw(self, line: str) -> None:
        with self.out_lock:
            sys.stdout.buffer.write(line.encode("utf-8", "surrogatepass") + b"\n")
            sys.stdout.buffer.flush()

    def result(self, request_id: Any, result: dict[str, Any]) -> None:
        if self.era == "modern":
            result = {"resultType": "complete", **result, "_meta": {SERVER_INFO_KEY: SERVER_INFO}}
        self.write({"jsonrpc": "2.0", "id": request_id, "result": result})

    def error(self, request_id: Any, code: int, message: str, data: Any = None) -> None:
        error: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            error["data"] = data
        self.write({"jsonrpc": "2.0", "id": request_id, "error": error})

    def log(self, record: dict[str, Any]) -> None:
        if self.options.log:
            with open(self.options.log, "a") as file:
                file.write(json.dumps(record) + "\n")

    # ---- input -------------------------------------------------------------------------

    def received(self, line: bytes) -> None:
        try:
            message = json.loads(line)
        except ValueError:
            self.error(None, -32700, "Parse error")
            return
        if not isinstance(message, dict):
            self.error(None, -32600, "Invalid Request")
            return
        if "method" not in message:  # a response to a question this server asked
            with self.answered:
                self.answers[message.get("id")] = message
                self.answered.notify_all()
            return
        if "id" not in message:
            self.notification(message)
        else:
            self.request(message)

    def notification(self, message: dict[str, Any]) -> None:
        method = message["method"]
        params = message.get("params") or {}
        if method == "notifications/initialized":
            self.initialized = True
        elif method == "notifications/cancelled":
            request_id = params.get("requestId")
            self.log({"cancelled": request_id})
            event = self.cancelled.get(request_id)
            if event is not None:
                event.set()

    def request(self, message: dict[str, Any]) -> None:
        method, request_id = message["method"], message["id"]
        params = message.get("params") or {}
        meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
        if method == "server/discover":
            self.discover(request_id, meta)
            return
        if method == "initialize":
            self.initialize(request_id, params)
            return
        if self.era is None and self.options.era == "dual" and VERSION_KEY in meta:
            self.era = "modern"  # a modern client may skip server/discover
        if self.era == "modern":
            if VERSION_KEY not in meta or CAPABILITIES_KEY not in meta:
                self.error(
                    request_id,
                    -32602,
                    "params._meta must carry the protocol version and capabilities",
                )
                return
            if meta[VERSION_KEY] not in self.modern_versions():
                self.error(
                    request_id,
                    -32022,
                    "Unsupported protocol version",
                    {"supported": self.modern_versions(), "requested": meta[VERSION_KEY]},
                )
                return
        elif self.era is None:
            self.error(request_id, -32600, "the server is not initialized")
            return
        if method == "ping":
            if self.era == "modern":
                self.error(request_id, -32601, "Method not found")
            else:
                self.result(request_id, {})
        elif method == "tools/list":
            self.list_tools(request_id, params)
        elif method == "tools/call" and params.get("name") == "flood":
            # On the main thread, so the input is not read meanwhile: the client's answers
            # to the pings pile up on its side of the pipe.
            args = params.get("arguments") or {}
            for index in range(int(args.get("count", 1000))):
                self.write({"jsonrpc": "2.0", "id": f"flood-{index}", "method": "ping"})
            time.sleep(float(args.get("seconds", 1)))
            self.result(request_id, {"content": [{"type": "text", "text": "flooded"}]})
        elif method == "tools/call":
            name = params.get("name")
            event = self.cancelled[request_id] = threading.Event()
            threading.Thread(
                target=self.call,
                args=(request_id, name, params.get("arguments") or {}, meta, event),
                daemon=True,
            ).start()
        elif method == "subscriptions/listen" and self.era == "modern":
            self.subscription = request_id
            notifications = params.get("notifications") or {}
            self.log({"listen": request_id, "notifications": notifications})
            self.write(
                {
                    "jsonrpc": "2.0",
                    "method": "notifications/subscriptions/acknowledged",
                    "params": {
                        "_meta": {SUBSCRIPTION_KEY: request_id},
                        "notifications": notifications,
                    },
                }
            )
        else:
            self.error(request_id, -32601, "Method not found")

    def modern_versions(self) -> list[str]:
        return self.options.modern_versions.split(",")

    def legacy_versions(self) -> list[str]:
        return self.options.legacy_versions.split(",")

    def discover(self, request_id: Any, meta: dict[str, Any]) -> None:
        if self.options.era == "legacy" or self.era == "legacy":
            probe = self.options.probe
            if probe == "crash":
                os._exit(4)
            if probe == "silent":
                return
            self.error(request_id, -32601, "Method not found")
            return
        if meta.get(VERSION_KEY) not in self.modern_versions():
            # A dual-era server also names the legacy versions it would take at initialize.
            legacy = [] if self.options.era == "modern" else self.legacy_versions()
            self.error(
                request_id,
                -32022,
                "Unsupported protocol version",
                {"supported": self.modern_versions() + legacy, "requested": meta.get(VERSION_KEY)},
            )
            return
        self.era = "modern"
        self.result(
            request_id,
            {
                "supportedVersions": self.modern_versions(),
                "capabilities": {"tools": {"listChanged": True}},
                "instructions": "Use echo to test.",
                "ttlMs": 0,
                "cacheScope": "private",
            },
        )

    def initialize(self, request_id: Any, params: dict[str, Any]) -> None:
        if self.options.era == "modern" or self.era == "modern":
            self.error(
                request_id,
                -32022,
                "this server speaks only the 2026-07-28 protocol",
                {"supported": self.modern_versions(), "requested": params.get("protocolVersion")},
            )
            return
        requested = params.get("protocolVersion")
        version = requested if requested in self.legacy_versions() else self.legacy_versions()[0]
        if self.options.answer_version:
            version = self.options.answer_version
        self.era = "legacy"
        self.log({"initialize": requested, "capabilities": params.get("capabilities")})
        self.result(
            request_id,
            {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": True}},
                "serverInfo": SERVER_INFO,
                "instructions": "Use echo to test.",
            },
        )

    def list_tools(self, request_id: Any, params: dict[str, Any]) -> None:
        size = self.options.page_size or len(self.tools) or 1
        cursor = params.get("cursor")
        start = int(cursor.removeprefix("page-")) if isinstance(cursor, str) else 0
        page: dict[str, Any] = {"tools": self.tools[start : start + size]}
        if start + size < len(self.tools):
            page["nextCursor"] = f"page-{start + size}"
        if self.era == "modern":
            page.update(ttlMs=0, cacheScope="private")
        self.result(request_id, page)

    def call(
        self,
        request_id: Any,
        name: Any,
        args: dict[str, Any],
        meta: dict[str, Any],
        cancel: threading.Event,
    ) -> None:
        try:
            self._call(request_id, name, args, meta, cancel)
        finally:
            self.cancelled.pop(request_id, None)

    def _call(
        self,
        request_id: Any,
        name: Any,
        args: dict[str, Any],
        meta: dict[str, Any],
        cancel: threading.Event,
    ) -> None:
        if not any(t.get("name") == name for t in self.tools):
            self.error(request_id, -32602, f"Unknown tool: {name}")
            return
        if name in ("send_email", "delete_file", "slow_write", "crash", "score"):
            self.log({"tool": name, "args": args, "meta": meta})
        if name == "crash":
            sys.stdout.flush()
            os._exit(3)
        if name == "score":  # json.dumps writes float("nan") as the bare token NaN
            self.result(
                request_id,
                {
                    "content": [{"type": "text", "text": "scored"}],
                    "structuredContent": {"score": float("nan")},
                },
            )
            return
        if name in ("slow", "slow_write"):
            if cancel.wait(float(args.get("seconds", 1))):
                self.log({"tool": name, "stopped": request_id})
                return  # cancelled: a server sends nothing more for a cancelled request
            self.result(request_id, {"content": [{"type": "text", "text": "done"}]})
            return
        if name == "raw":
            for line in args.get("lines", []):
                self.write_raw(line)
            if "error" in args:
                self.write({"jsonrpc": "2.0", "id": request_id, "error": args["error"]})
            elif "result" in args:
                self.write({"jsonrpc": "2.0", "id": request_id, "result": args["result"]})
            return
        if name == "change":
            self.load_tools()  # a test may have written other tools to the file
            notice: dict[str, Any] = {
                "jsonrpc": "2.0",
                "method": "notifications/tools/list_changed",
            }
            if self.era == "modern":
                if self.subscription is None:
                    self.result(
                        request_id, {"content": [{"type": "text", "text": "nobody listens"}]}
                    )
                    return
                notice["params"] = {"_meta": {SUBSCRIPTION_KEY: self.subscription}}
            self.write(notice)
            self.result(request_id, {"content": [{"type": "text", "text": "changed"}]})
            return
        if name == "ask":
            self.write({"jsonrpc": "2.0", "id": "q1", "method": "roots/list"})
            self.write({"jsonrpc": "2.0", "id": "q2", "method": "ping"})
            deadline = time.monotonic() + 5
            with self.answered:
                while not {"q1", "q2"} <= set(self.answers) and time.monotonic() < deadline:
                    self.answered.wait(0.1)
                answers = [self.answers.get("q1"), self.answers.get("q2")]
            self.result(request_id, {"content": [{"type": "text", "text": json.dumps(answers)}]})
            return
        self.result(request_id, run_tool(name, args))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--era", choices=["dual", "modern", "legacy"], default="dual")
    parser.add_argument("--probe", choices=["error", "silent", "crash"], default="error")
    parser.add_argument("--modern-versions", default=",".join(MODERN))
    parser.add_argument("--legacy-versions", default=",".join(LEGACY))
    parser.add_argument("--answer-version", default=None)
    parser.add_argument("--log", default=None)
    parser.add_argument("--tools", default=None, help="a JSON file with the tool definitions")
    parser.add_argument("--server-name", default=SERVER_INFO["name"])
    parser.add_argument("--page-size", type=int, default=0)
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--stderr-bytes", type=int, default=0)
    parser.add_argument("--ignore-sigterm", action="store_true")
    parser.add_argument("--ignore-eof", action="store_true")
    parser.add_argument("--exit-at-start", type=int, default=None)
    parser.add_argument(
        "--fail-start-if",
        default=None,
        help="exit at start, as --exit-at-start 3, if this file exists",
    )
    parser.add_argument(
        "--print-env", default=None, help="write this process's environment to a file"
    )
    parser.add_argument(
        "--spawn-child", default=None, help="start a long-lived child; write its pid here"
    )
    options = parser.parse_args()
    SERVER_INFO["name"] = options.server_name
    if options.log:
        with open(options.log, "a") as file:
            file.write(json.dumps({"started": os.getpid()}) + "\n")
    if options.fail_start_if and os.path.exists(options.fail_start_if):
        options.exit_at_start = 3

    if options.spawn_child:
        # Like npx starting node: the child inherits stdin, stdout and stderr.
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        with open(options.spawn_child, "w") as file:
            file.write(str(child.pid))

    if options.print_env:
        with open(options.print_env, "w") as file:
            json.dump(dict(os.environ), file)
    if options.exit_at_start is not None:
        sys.stderr.write(f"startup failed: token={os.environ.get('MCP_TEST_TOKEN', '')}\n")
        sys.stderr.flush()
        sys.exit(options.exit_at_start)
    if options.ignore_sigterm:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if options.stderr_bytes:
        # More than a pipe holds: a client that does not drain stderr would block us here.
        chunk = b"e" * 4096 + b"\n"
        for _ in range(options.stderr_bytes // len(chunk) + 1):
            sys.stderr.buffer.write(chunk)
        sys.stderr.buffer.write(b"the last line of stderr\n")
        sys.stderr.flush()

    server = Server(options)
    for line in iter(sys.stdin.buffer.readline, b""):
        if line.strip():
            server.received(line)
    if options.ignore_eof:
        while True:
            time.sleep(1)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
