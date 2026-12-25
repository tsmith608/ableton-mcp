"""Load browser items onto new tracks named "MCP test ..." and print what arrived.

    uv run python dev/load_check.py [<uri> ...] [--find <words>]

--find adds the first match in the saved library (see library.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from MCP_Server.library import search  # noqa: E402
from MCP_Server.server import AbletonConnection  # noqa: E402

MAX_TRACKS = 16  # Live Intro's limit


def main(args):
    uris = list(args)
    while "--find" in uris:
        at = uris.index("--find")
        words = uris[at + 1]
        found = search(words, limit=1)["items"]
        uris[at:at + 2] = [found[0]["uri"]] if found else []
        if not found:
            print("FAIL  nothing in the library matches", words)
    live = AbletonConnection("localhost", 9877)
    if live.send_command("get_session_info")["track_count"] + len(uris) > MAX_TRACKS:
        raise SystemExit("STOPPED: not enough free tracks in this set")
    failed = 0
    for number, uri in enumerate(uris, 1):
        try:
            track = live.send_command("edit_structure", {"action": "create_track", "kind": "midi", "name": "MCP test %d" % number})
            result = live.send_command("load_browser_item", {"track_index": track["track_index"], "item_uri": uri})
            print("PASS  %s: loaded %s" % (uri, result["new_devices"]))
        except Exception as error:
            failed += 1
            print("FAIL  %s: %s" % (uri, error))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
