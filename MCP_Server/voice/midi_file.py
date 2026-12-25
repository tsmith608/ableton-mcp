"""Write a one-track Standard MIDI File. No dependencies."""

from __future__ import annotations

import struct
from typing import Dict, Iterable

PPQ = 480


def _varlen(value: int) -> bytes:
    out = [value & 0x7F]
    while value := value >> 7:
        out.append(0x80 | value & 0x7F)
    return bytes(reversed(out))


def write_midi(path, notes: Iterable[Dict], bpm: float, drums: bool = False, name: str = "",
               length_beats: float = 0.0) -> None:
    """Write ``notes`` (times in beats) to ``path``.

    ``drums`` puts them on MIDI channel 10. ``length_beats`` pads the end, so a
    loop imports at its full length.
    """
    channel = 9 if drums else 0
    events = []
    for note in notes:
        pitch = int(note["pitch"])
        start = max(0, round(note["start_time"] * PPQ))
        end = max(start + 1, round((note["start_time"] + note.get("duration", 0.25)) * PPQ))
        velocity = min(127, max(1, int(note.get("velocity", 100))))
        events.append((start, 1, bytes([0x90 | channel, pitch, velocity])))
        events.append((end, 0, bytes([0x80 | channel, pitch, 0])))
    events.sort()  # at equal times note-offs come first, so repeated notes retrigger

    title = name.encode("utf-8")
    track = b"\x00\xff\x03" + _varlen(len(title)) + title
    track += b"\x00\xff\x51\x03" + round(60_000_000 / bpm).to_bytes(3, "big")
    track += b"\x00\xff\x58\x04\x04\x02\x18\x08"
    now = 0
    for time, _, message in events:
        track += _varlen(time - now) + message
        now = time
    track += _varlen(max(0, round(length_beats * PPQ) - now)) + b"\xff\x2f\x00"
    with open(path, "wb") as f:
        f.write(b"MThd" + struct.pack(">IHHH", 6, 0, 1, PPQ))
        f.write(b"MTrk" + struct.pack(">I", len(track)) + track)
