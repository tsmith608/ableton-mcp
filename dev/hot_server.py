"""Run the MCP server from this folder and restart it when its code changes.

The MCP client (Claude Desktop) starts this file and stays connected to it.
The real server runs as a child process. When a watched file changes, the child
is replaced and the client's original handshake is replayed, so the client
never sees a disconnect. Changes to this file need a client restart.
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WATCHED = [ROOT / "MCP_Server", ROOT / "AbletonMCP_Remote_Script"]
COMMAND = [sys.executable, "-c", "from MCP_Server.server import main; main()"]
POLL_SECONDS = 1.0
# Ableton needs a moment to load its half before the new server says hello.
SETTLE_SECONDS = 3.0
REPLAY_ID = "hot-server-initialize"


def log(text):
    print("[hot_server] " + text, file=sys.stderr, flush=True)


def snapshot():
    found = {}
    for folder in WATCHED:
        for path in folder.rglob("*.py"):
            try:
                info = path.stat()
            except OSError:
                continue
            found[str(path)] = (info.st_mtime_ns, info.st_size)
    return found


def sources_compile():
    for path in sorted((ROOT / "MCP_Server").rglob("*.py")):
        try:
            compile(path.read_bytes(), str(path), "exec")
        except (SyntaxError, ValueError, OSError) as error:
            log("not reloading, %s: %s" % (path.name, error))
            return False
    return True


class HotServer:
    def __init__(self, command=None, out=None):
        self.command = command or COMMAND
        self.out = out or sys.stdout.buffer
        self.out_lock = threading.Lock()
        self.lock = threading.RLock()
        self.child = None
        self.initialize = None
        self.initialized = None
        self.pending = {}
        self.replayed = threading.Event()

    def send_client(self, message):
        with self.out_lock:
            self.out.write(json.dumps(message).encode("utf-8") + b"\n")
            self.out.flush()

    def start(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8")
        child = subprocess.Popen(self.command, cwd=str(ROOT), env=env,
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.child = child
        threading.Thread(target=self._read_child, args=(child,), daemon=True).start()

    def _write_child(self, message):
        try:
            self.child.stdin.write(json.dumps(message).encode("utf-8") + b"\n")
            self.child.stdin.flush()
            return True
        except (OSError, ValueError):
            return False

    def _read_child(self, child):
        for line in child.stdout:
            try:
                message = json.loads(line)
            except ValueError:
                log("ignored non-JSON output from the server")
                continue
            if message.get("id") == REPLAY_ID and "method" not in message:
                self.replayed.set()
                continue
            if "method" not in message:
                self.pending.pop(json.dumps(message.get("id")), None)
            self.send_client(message)
        if child is self.child:
            self._fail_pending("The Ableton server stopped. It restarts when its code changes.")

    def _fail_pending(self, reason):
        for key in list(self.pending):
            if self.pending.pop(key, None):
                self.send_client({"jsonrpc": "2.0", "id": json.loads(key),
                                  "error": {"code": -32000, "message": reason}})

    def from_client(self, message):
        with self.lock:
            method = message.get("method")
            if method == "initialize":
                self.initialize = message
            elif method == "notifications/initialized":
                self.initialized = message
            is_request = method is not None and "id" in message
            if is_request:
                self.pending[json.dumps(message["id"])] = True
            if not self._write_child(message) and is_request:
                self._fail_pending("The Ableton server is not running. Check its log.")

    def stop_child(self):
        child, self.child = self.child, None
        if child is None:
            return
        try:
            child.stdin.close()
        except OSError:
            pass
        try:
            child.wait(5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()

    def restart(self):
        with self.lock:
            self.stop_child()
            self._fail_pending("The Ableton server was updated. Check Ableton before trying this again.")
            self.replayed.clear()
            self.start()
            if self.initialize:
                self._write_child(dict(self.initialize, id=REPLAY_ID))
                if not self.replayed.wait(30):
                    log("the updated server did not start; fix the code and save again")
                    return False
                if self.initialized:
                    self._write_child(self.initialized)
                    self.send_client({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})
            log("server reloaded")
            return True

    def watch(self):
        loaded = snapshot()
        while True:
            time.sleep(POLL_SECONDS)
            now = snapshot()
            if now == loaded:
                continue
            time.sleep(SETTLE_SECONDS)
            if snapshot() != now:
                continue
            loaded = now
            # Let a running command finish, for up to a minute.
            deadline = time.monotonic() + 60
            while self.pending and time.monotonic() < deadline:
                time.sleep(0.2)
            if sources_compile():
                self.restart()


def main():
    server = HotServer()
    server.start()
    threading.Thread(target=server.watch, daemon=True).start()
    try:
        for line in sys.stdin.buffer:
            if not line.strip():
                continue
            try:
                message = json.loads(line)
            except ValueError:
                continue
            server.from_client(message)
    finally:
        server.stop_child()


if __name__ == "__main__":
    main()
