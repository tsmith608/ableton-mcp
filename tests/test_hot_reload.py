"""The dev loaders swap in changed code without dropping Live or the client."""
import importlib.util
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SCRIPT = """
class Script(object):
    def __init__(self, c):
        self.c = c
        c.starting()
        if {fail}: raise RuntimeError('boom')
        self._command_requests = set()
    version = {version}
    def update_display(self): self.c.events.append(('tick', self.version))
    def disconnect(self): self.c.events.append(('bye', self.version))
def create_instance(c): return Script(c)
"""


class FakeC:
    def __init__(self):
        self.events, self.messages = [], []
        self.starting = lambda: None

    def log_message(self, text):
        self.messages.append(text)

    show_message = log_message


@pytest.fixture
def live(tmp_path):
    source = tmp_path / "script.py"
    stamp = [1000]

    def write(version, fail=False, text=None):
        source.write_text(text if text is not None else SCRIPT.format(version=version, fail=fail))
        stamp[0] += 10
        os.utime(source, (stamp[0], stamp[0]))

    write(1)
    loader = load(ROOT / "dev" / "live_loader.py", "live_loader_under_test")
    loader.SOURCE = str(source)
    loader.CHECK_SECONDS = 0
    c = FakeC()
    return loader.create_instance(c), c, write


def ticks(script, count=3):
    for _ in range(count):
        script.update_display()


def test_loader_swaps_script(live):
    script, c, write = live
    ticks(script)
    assert script.version == 1
    write(2)
    ticks(script)
    assert script.version == 2
    assert c.events.count(("bye", 1)) == 1


def test_loader_answers_live_while_swapping(live):
    script, c, write = live
    answers = []
    c.starting = lambda: answers.append(script.version)
    write(2)
    ticks(script)
    assert answers == [1] and script.version == 2


def test_loader_keeps_running_version_on_syntax_error(live):
    script, c, write = live
    write(2, text="def broken(:")
    ticks(script)
    assert script.version == 1 and ("bye", 1) not in c.events
    write(3)
    ticks(script)
    assert script.version == 3


def test_loader_falls_back_when_new_version_fails_to_start(live):
    script, c, write = live
    write(2, fail=True)
    ticks(script)
    assert script.version == 1
    assert any("going back" in m for m in c.messages)


def test_loader_waits_for_running_command(live):
    script, c, write = live
    script._command_requests.add("busy")
    write(2)
    ticks(script, 5)
    assert script.version == 1
    script._command_requests.clear()
    ticks(script)
    assert script.version == 2


def test_install_fills_in_source_and_backs_up(tmp_path):
    install = load(ROOT / "dev" / "install_dev.py", "install_dev_under_test")
    old = tmp_path / "Remote Scripts" / "AbletonMCP" / "__init__.py"
    old.parent.mkdir(parents=True)
    old.write_text("old")
    target = install.install(tmp_path)
    installed = load(target, "installed_loader")
    assert Path(installed.SOURCE) == ROOT / "AbletonMCP_Remote_Script" / "__init__.py"
    assert target.with_name("__init__.py.bak").read_text() == "old"
    assert install.install(tmp_path) == target


def test_server_reload_keeps_client_connected(tmp_path):
    for folder in ("dev", "MCP_Server", "AbletonMCP_Remote_Script"):
        (tmp_path / folder).mkdir()
    (tmp_path / "dev" / "hot_server.py").write_bytes((ROOT / "dev" / "hot_server.py").read_bytes())
    (tmp_path / "MCP_Server" / "__init__.py").write_text("")
    server = tmp_path / "MCP_Server" / "server.py"
    body = """
from mcp.server.fastmcp import FastMCP
mcp = FastMCP("t")
@mcp.tool()
def version() -> str:
    return "%s"
def main(): mcp.run()
"""
    server.write_text(body % "one")
    proc = subprocess.Popen([sys.executable, str(tmp_path / "dev" / "hot_server.py")],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    inbox = queue.Queue()
    threading.Thread(target=lambda: [inbox.put(json.loads(line)) for line in proc.stdout], daemon=True).start()

    def send(**message):
        proc.stdin.write(json.dumps(dict(jsonrpc="2.0", **message)).encode() + b"\n")
        proc.stdin.flush()

    def call(ident):
        send(id=ident, method="tools/call", params={"name": "version", "arguments": {}})
        reply = inbox.get(timeout=20)
        assert reply["id"] == ident
        return reply["result"]["content"][0]["text"]

    try:
        send(id=0, method="initialize", params={"protocolVersion": "2024-11-05", "capabilities": {},
                                                "clientInfo": {"name": "t", "version": "1"}})
        assert inbox.get(timeout=20)["id"] == 0
        send(method="notifications/initialized")
        assert call(1) == "one"
        server.write_text("def broken(:")
        time.sleep(6)
        assert call(2) == "one"
        server.write_text(body % "two!")
        assert inbox.get(timeout=30)["method"] == "notifications/tools/list_changed"
        assert call(3) == "two!"
    finally:
        proc.stdin.close()
        proc.wait(15)
