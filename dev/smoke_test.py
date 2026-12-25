"""Try the main tools against a running Ableton. Use a new, empty set.

    uv run python dev/smoke_test.py

It stops before changing anything if the open set contains any clips, unless
you add --use-open-set. Existing tracks are never edited either way. It adds
two tracks named "MCP test" and leaves them there; close the set without saving.
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["ABLETON_MCP_DISABLE_TELEMETRY"] = "true"

from MCP_Server.samples import search  # noqa: E402
from MCP_Server.server import AbletonConnection  # noqa: E402

live = AbletonConnection("localhost", 9877)
failures = []


def send(command, **params):
    return live.send_command(command, params)


def check(name, action):
    try:
        print("PASS  %s: %s" % (name, action()))
    except Exception as error:
        failures.append(name)
        print("FAIL  %s: %s" % (name, error))


def set_is_empty():
    snapshot = send("get_session_snapshot", include_notes=False, include_params=False)
    for track in snapshot["tracks"]:
        if track["arrangement_clips"] or any(slot["has_clip"] for slot in track["clip_slots"]):
            return False
    return True


def main():
    info = send("get_script_info")
    print("Connected: script", info["script_version"])
    if "--use-open-set" not in sys.argv and not set_is_empty():
        raise SystemExit("STOPPED: the open set has clips. Open a new set and run this again.")

    track = send("edit_structure", action="create_track", kind="midi", name="MCP test", clip_length=16)
    index = track["track_index"]

    def address():
        ids = send("get_target_identity", track_index=index, clip_index=0)
        return {"track_index": index, "target_id": ids["target_id"], "clip_index": 0, "clip_id": ids["clip"]["target_id"]}

    def volume():
        send("write_automation", parameter="volume", points=[
            {"time": 0, "display_value": "-inf dB"}, {"time": 16, "display_value": "0 dB"}], **address())
        seen = send("get_automation", track_index=index, clip_index=0, parameter="volume", samples=5)["samples"]
        assert seen[0]["value"] < seen[2]["value"] < seen[4]["value"], seen
        return [s["display"] for s in seen]

    def sweep():
        found = send("search_browser", query="Auto Filter", category="audio_effects")["results"]
        item = next(r for r in found if r["name"] == "Auto Filter" and r["is_loadable"])
        send("load_browser_item", track_index=index, item_uri=item["uri"])
        device = send("get_device_chain", track_index=index)["devices"][-1]
        cutoff = next(p for p in device["parameters"] if "freq" in p["name"].lower())
        send("write_automation", parameter="device", device_path=device["device_path"], device_id=device["target_id"],
             parameter_index=cutoff["parameter_index"], parameter_id=cutoff["parameter_id"],
             points=[{"time": 0, "display_value": "200 Hz"}, {"time": 16, "display_value": "8 kHz"}], **address())
        seen = send("get_automation", track_index=index, clip_index=0, parameter="device", samples=5,
                    device_path=device["device_path"], parameter_index=cutoff["parameter_index"])["samples"]
        assert seen[0]["value"] < seen[2]["value"] < seen[4]["value"], seen
        return [s["display"] for s in seen]

    def arrangement():
        send("duplicate_session_clip_to_arrangement", track_index=index, clip_index=0, destination_time=0)
        clips = send("get_arrangement_clips", track_index=index)["clips"]
        assert len(clips) == 1, clips
        report = send("get_mixer_state", track_index=index)["volume"]
        cutoffs = [p for d in send("get_device_chain", track_index=index)["devices"] for p in d["parameters"]
                   if "freq" in p["name"].lower()]
        return "volume automation %s, filter automation %s" % (
            report.get("automation"), cutoffs[0].get("automation") if cutoffs else "n/a")

    def splice():
        sample = search(limit=1)["samples"][0]
        audio = send("edit_structure", action="create_track", kind="audio", name="MCP test Splice")
        result = send("create_audio_clip", track_index=audio["track_index"], clip_index=0, path=sample["path"])
        return "%s, %s beats" % (result["name"], result["length"])

    def reload_script():
        old = send("get_target_identity", track_index=0)["target_id"]
        os.utime(ROOT / "AbletonMCP_Remote_Script" / "__init__.py")
        deadline = time.time() + 20
        while time.time() < deadline:
            time.sleep(1)
            try:
                # IDs belong to one running copy, so a new ID means a new copy.
                if send("get_target_identity", track_index=0)["target_id"] != old:
                    return "Ableton picked up a changed file without restarting"
            except Exception:
                live.disconnect()
        raise RuntimeError("the script did not reload within 20 seconds")

    check("volume fade", volume)
    check("filter sweep", sweep)
    check("copy to Arrangement", arrangement)
    check("load a Splice sample", splice)
    check("live reload in Ableton", reload_script)
    print("%d failed" % len(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
