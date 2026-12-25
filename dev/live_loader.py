"""Hot-reloading loader that Ableton Live runs in place of the Remote Script.

dev/install_dev.py copies this file to <User Library>/Remote Scripts/AbletonMCP/
__init__.py and fills in SOURCE. Live keeps this small object for the whole
session. It runs the real script from SOURCE and swaps in a new copy when that
file changes. Changes to this loader itself still need a Live restart.
"""
from __future__ import absolute_import, print_function, unicode_literals

import os
import time
import traceback
import types

SOURCE = "@@SOURCE@@"
CHECK_SECONDS = 1.0


def _stamp():
    try:
        info = os.stat(SOURCE)
        return (info.st_mtime, info.st_size)
    except OSError:
        return None


def _load():
    """Compile and run the source as a fresh module; raises if it is broken."""
    with open(SOURCE, "rb") as handle:
        code = compile(handle.read(), SOURCE, "exec")
    module = types.ModuleType(str("AbletonMCP_live"))
    module.__file__ = SOURCE
    exec(code, module.__dict__)
    return module


class HotReloader(object):
    """Forwards everything Live asks for to the current script instance."""

    def __init__(self, c_instance):
        self._c = c_instance
        self._next_check = 0.0
        self._pending = None
        self._loaded = _stamp()
        self._module = _load()
        self._script = self._module.create_instance(c_instance)

    def __getattr__(self, name):
        # Only reached for names not defined on this class.
        if name.startswith("__") or name == "_script":
            raise AttributeError(name)
        return getattr(self._script, name)

    def _say(self, text):
        try:
            self._c.log_message("AbletonMCP loader: " + text)
            self._c.show_message("AbletonMCP: " + text.splitlines()[0])
        except Exception:
            pass

    def disconnect(self):
        if self._script is not None:
            self._script.disconnect()

    def update_display(self):
        if self._script is not None:
            self._script.update_display()
        now = time.time()
        if now >= self._next_check:
            self._next_check = now + CHECK_SECONDS
            self._check()

    def _check(self):
        stamp = _stamp()
        if stamp is None or stamp == self._loaded:
            self._pending = None
            return
        if stamp != self._pending:
            # Wait for one unchanged check so a half-written file is not loaded.
            self._pending = stamp
            return
        script = self._script
        # Never interrupt a command that Live is part-way through.
        if script is not None and (getattr(script, "_active_deferred", None)
                                   or getattr(script, "_command_requests", None)):
            return
        self._pending = None
        self._loaded = stamp
        self._reload()

    def _reload(self):
        try:
            module = _load()
        except Exception:
            self._say("update has an error, still running the previous version\n"
                      + traceback.format_exc())
            return
        previous = self._module
        if self._script is not None:
            try:
                self._script.disconnect()
            except Exception:
                self._say("problem closing the previous version\n" + traceback.format_exc())
        # The closed script stays in place until the new one is ready, because
        # Live asks this object questions while the new one starts.
        try:
            self._script = module.create_instance(self._c)
            self._module = module
            self._say("script reloaded")
        except Exception:
            self._say("update failed to start, going back to the previous version\n"
                      + traceback.format_exc())
            self._script = previous.create_instance(self._c)


def create_instance(c_instance):
    return HotReloader(c_instance)
