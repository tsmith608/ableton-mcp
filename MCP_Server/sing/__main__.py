"""python -m MCP_Server.sing take.mp4 [--bpm 120] [--key "F# minor"] [--along] [--octaves -1] [--out folder]"""
import argparse
import json
from pathlib import Path

from ..voice import write_midi
from . import transcribe_melody

p = argparse.ArgumentParser(prog="python -m MCP_Server.sing", description="Sung melody to tuned MIDI")
p.add_argument("recording", type=Path)
p.add_argument("--bpm", type=float, help="tempo, if known")
p.add_argument("--key", help="put every note in this key, e.g. 'F# minor'")
p.add_argument("--along", action="store_true", help="sung along to the track, so already at its pitch")
p.add_argument("--octaves", type=int, default=0)
p.add_argument("--out", type=Path, default=Path("."))
a = p.parse_args()
r = transcribe_melody(a.recording, a.bpm, a.key, a.along, a.octaves)
a.out.mkdir(parents=True, exist_ok=True)
for suffix, notes in (("melody", r["notes"]), ("melody as sung", r["performance"])):
    write_midi(a.out / f"{a.recording.stem} {suffix}.mid", notes, r["bpm"], name=a.recording.stem, length_beats=4 * r["bars"])
print(json.dumps({k: v for k, v in r.items() if k not in ("notes", "performance")}, indent=1))
