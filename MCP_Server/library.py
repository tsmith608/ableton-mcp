"""A saved list of everything loadable in Ableton's browser.

Walking the whole browser takes a while, so it is scanned once in the
background, stored on this computer, and searched from there.
"""
import json
import os
import threading
import time
from pathlib import Path

CATEGORIES = ("instruments", "drums", "sounds", "audio_effects", "midi_effects",
              "plugins", "user_library", "packs", "max_for_live")
MAX_FOLDERS = 20000
MAX_DEPTH = 12

_lock = threading.Lock()
_status = {"running": False}


def library_file():
    return Path(os.environ.get("ABLETON_MCP_LIBRARY_FILE") or Path.home() / ".ableton-mcp" / "library.json")


def load():
    try:
        return json.loads(library_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"categories": {}}


def _save(data):
    target = library_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".tmp")
    partial.write_text(json.dumps(data), encoding="utf-8")
    os.replace(partial, target)


def is_set(name):
    return name.lower().endswith((".als", ".alp"))


def scan_category(send, category, budget, on_folder=lambda: None):
    """List loadable items below one browser category, folder by folder."""
    items, problems, waiting = [], [], [(category, 0)]
    while waiting:
        path, depth = waiting.pop()
        if budget[0] <= 0:
            problems.append("stopped at the folder limit")
            break
        budget[0] -= 1
        try:
            result = send("get_browser_items_at_path", {"path": path})
        except (ConnectionError, OSError):
            raise
        except Exception as error:
            problems.append("%s: %s" % (path, error))
            continue
        on_folder()
        if result.get("error"):
            problems.append("%s: %s" % (path, result["error"]))
            continue
        for item in result["items"]:
            # Live Sets and Packs count as loadable, but opening one could replace the open set.
            if item["is_loadable"] and not is_set(item["name"]):
                items.append({"name": item["name"], "folder": path, "uri": item["uri"],
                              "is_device": bool(item["is_device"])})
            if item["is_folder"]:
                # The browser command splits paths on "/", so it cannot open these.
                if "/" in item["name"]:
                    problems.append("%s: cannot open '%s'" % (path, item["name"]))
                elif depth < MAX_DEPTH:
                    waiting.append((path + "/" + item["name"], depth + 1))
    return items, problems


def scan(send, categories=CATEGORIES):
    budget = [MAX_FOLDERS]
    for category in categories:
        _status.update(category=category)

        def count():
            _status["folders"] = _status.get("folders", 0) + 1

        items, problems = scan_category(send, category, budget, count)
        data = load()
        data["categories"][category] = {"items": items, "problems": problems[:50], "scanned_at": time.time()}
        _save(data)


def start_scan(connect, categories=None):
    """Scan in the background; returns at once with the current status."""
    chosen = tuple(categories or CATEGORIES)
    unknown = set(chosen) - set(CATEGORIES)
    if unknown:
        raise ValueError("Unknown categories: %s. Use: %s" % (", ".join(sorted(unknown)), ", ".join(CATEGORIES)))
    with _lock:
        if _status["running"]:
            return status()
        _status.clear()
        _status.update(running=True, folders=0, error=None)

    def work():
        try:
            connection = connect()
            try:
                scan(connection.send_command, chosen)
            finally:
                connection.disconnect()
        except Exception as error:
            _status["error"] = str(error)
        finally:
            _status["running"] = False

    threading.Thread(target=work, daemon=True).start()
    return status()


def status():
    summary = {name: {"items": len(part["items"]), "problems": part["problems"],
                      "scanned_at": time.strftime("%Y-%m-%d %H:%M", time.localtime(part["scanned_at"]))}
               for name, part in load()["categories"].items()}
    return {"scan": dict(_status), "saved": summary, "file": str(library_file())}


def search(query="", category=None, devices_only=False, limit=50):
    if category is not None and category not in CATEGORIES:
        raise ValueError("category must be one of: " + ", ".join(CATEGORIES))
    if not 1 <= limit <= 500:
        raise ValueError("limit must be 1..500")
    saved = load()["categories"]
    if not saved:
        raise ValueError("The library has not been scanned yet. Run scan_library first.")
    words = query.lower().split()
    found, total = [], 0
    for name, part in saved.items():
        if category and name != category:
            continue
        for item in part["items"]:
            # Lists saved by an earlier version may still hold sets.
            if is_set(item["name"]):
                continue
            # Ableton does not flag third-party plugins as devices.
            device = item["is_device"] or name == "plugins"
            where = (item["folder"] + "/" + item["name"]).lower()
            if (devices_only and not device) or any(word not in where for word in words):
                continue
            total += 1
            if len(found) < limit:
                found.append(item)
    return {"matches": total, "items": found}
