"""python -m MCP_Server.voice take.mp4 [--bpm 92] [--teach sounds.mp4] [--out folder]

Writes ``<name> loop.mid``, ``<name> as played.mid`` and ``<name> preview.wav``.
"""

import argparse
import json
from pathlib import Path

import soundfile as sf

from . import transcribe, write_midi
from .preview import render


def main():
    parser = argparse.ArgumentParser(prog="python -m MCP_Server.voice", description="Beatbox recording to drum MIDI")
    parser.add_argument("recording", type=Path)
    parser.add_argument("--bpm", type=float, help="tempo, if known")
    parser.add_argument("--teach", type=Path, help="recording of each drum, the same number of times each")
    parser.add_argument("--teach-order", default="kick,snare,hat")
    parser.add_argument("--name", help="name for the files (default: the recording's)")
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()

    result = transcribe(args.recording, bpm=args.bpm, teach=args.teach, teach_order=args.teach_order.split(","))
    name = args.name or args.recording.stem
    args.out.mkdir(parents=True, exist_ok=True)
    loop, beats = result["loop"], result["loop"]["bars"] * 4
    write_midi(args.out / f"{name} loop.mid", loop["notes"], result["bpm"], True, name, beats)
    write_midi(args.out / f"{name} as played.mid", result["performance"], result["bpm"], True, name)
    audio = render(loop["notes"], result["bpm"], beats, repeats=max(2, 8 // loop["bars"]))
    sf.write(args.out / f"{name} preview.wav", audio, 44100)
    print(loop["text"])
    print(json.dumps({k: v for k, v in result.items() if k not in ("loop", "performance", "hits")}
                     | {k: loop[k] for k in ("bars", "agreement", "repeats")}))
    unsure = [h for h in result["hits"] if h["confidence"] < 0.8]
    print(f"{len(result['hits'])} hits, {len(unsure)} unsure", unsure[:12])


if __name__ == "__main__":
    main()
