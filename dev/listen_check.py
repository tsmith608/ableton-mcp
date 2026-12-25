"""Listen to the open set once and print what was heard.

    uv run python dev/listen_check.py [bars] [track number]

With a track number, that track is soloed while recording, then solo is put back.
Playback starts if it is stopped, and stops again afterwards.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["ABLETON_MCP_DISABLE_TELEMETRY"] = "true"

from MCP_Server.live_listen import listen  # noqa: E402
from MCP_Server.server import AbletonConnection  # noqa: E402

bars = int(sys.argv[1]) if len(sys.argv) > 1 else 2
track = int(sys.argv[2]) - 1 if len(sys.argv) > 2 else None
live = AbletonConnection("localhost", 9877)
print(json.dumps(listen(live.send_command, bars=bars, track_index=track), indent=2))
