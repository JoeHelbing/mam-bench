"""Runs only inside the private sandbox. Forward CLI requests over one turn's stdio."""

import base64
import json
import os
import secrets
import signal
import subprocess
import sys
import tempfile
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Queue
from threading import Lock, Thread
from typing import Any, BinaryIO

MAM = """#!/usr/bin/env python
import json, os, sys, urllib.request, urllib.error

req=urllib.request.Request(os.environ["SWARMCHAT_SERVER"]+"/v1/mam",
    json.dumps(sys.argv[1:]).encode(),
    {"Authorization":"Bearer "+os.environ["SWARMCHAT_TOKEN"]})
try:
    with urllib.request.urlopen(req) as response:
        print(response.read().decode())
except urllib.error.HTTPError as e:
    print(e.read().decode(),file=sys.stderr)
    sys.exit(1)
"""
OBSERVE = """import json
from pathlib import Path
def observe():
    return json.loads(Path(__file__).with_name("observation.json").read_text())
"""
token = secrets.token_hex(32)
pending: dict[str, Queue] = {}
lock = Lock()
snapshot = Path("observation.json")
transcript = Path("transcript.json")
child: subprocess.Popen | None = None
active_output: BinaryIO | None = None


def captured(output: BinaryIO) -> str:
    # Do not move the shell's write offset when a background command ends the turn.
    result = os.pread(output.fileno(), 65537, 0)
    text = result[:65536].decode(errors="replace")
    return text + ("\n[truncated]" if len(result) > 65536 else "")


def emit(**fields: object) -> None:
    with lock:
        print(json.dumps(fields), flush=True)


class Relay(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        if self.headers.get("Authorization") != "Bearer " + token:
            self.send_error(403)
            return
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 <= length <= 6 << 20:
            self.send_error(413)
            return
        key = secrets.token_hex(8)
        queue = pending[key] = Queue()
        try:
            data = self.rfile.read(length)
            method = self.path.removeprefix("/v1/")
            frame = {}
            if method == "mam" and (output := active_output) is not None:
                with suppress(ValueError, OSError):
                    if json.loads(data) == ["end"]:
                        frame["closing_output"] = captured(output)
            emit(id=key, method=method, data=base64.b64encode(data).decode(), **frame)
            answer = queue.get()
        finally:
            pending.pop(key, None)
        self.send_response(answer["status"])
        if "attachment" in answer:
            self.send_header("X-Attachment", json.dumps(answer["attachment"]))
            data = base64.b64decode(answer["body"])
        else:
            data = answer["body"].encode()
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        pass


def stop() -> None:
    if child is not None:
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)


def bash(frame: dict[str, Any]) -> None:
    global child, active_output
    transcript.write_text(frame["transcript"])
    with tempfile.TemporaryFile() as output:
        active_output = output
        child = subprocess.Popen(
            ["bash", "-c", frame["command"]],
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            status = str(child.wait(timeout=frame["timeout"]))
        except subprocess.TimeoutExpired:
            stop()
            child.wait()
            status = "timed out"
        child = None
        active_output = None
        text = captured(output)
    edited = None
    if transcript.is_file() and transcript.stat().st_size <= 8 << 20:
        with transcript.open("rb") as f:
            edited = f.read(8 << 20).decode(errors="replace")
    emit(output=f"{text}\n[exit {status}]", edit=edited if edited != frame["transcript"] else None)


def publish(view: dict[str, Any]) -> None:
    # A reader that already opened the file keeps its complete previous view.
    with tempfile.NamedTemporaryFile(mode="w", dir=snapshot.parent, delete=False) as tmp:
        json.dump(view, tmp)
    os.replace(tmp.name, snapshot)


def main() -> None:
    publish(json.loads(input())["snapshot"])
    Path("observe.py").write_text(OBSERVE)
    Path("mam").write_text(MAM)
    Path("mam").chmod(0o755)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Relay)
    os.environ.update(
        PATH=str(Path.cwd()) + ":" + os.environ["PATH"],
        SWARMCHAT_SERVER=f"http://127.0.0.1:{server.server_port}",
        SWARMCHAT_TOKEN=token,
    )
    Thread(target=server.serve_forever, daemon=True).start()
    emit(ready=True)
    try:
        for line in sys.stdin:
            frame = json.loads(line)
            if "command" in frame:
                Thread(target=bash, args=(frame,), daemon=True).start()
            elif frame.get("id") in pending:
                # Publish in host reply order before either HTTP handler resumes.
                if "snapshot" in frame:
                    publish(frame["snapshot"])
                pending[frame["id"]].put(frame)
    finally:
        stop()
        server.server_close()


if __name__ == "__main__":
    main()
