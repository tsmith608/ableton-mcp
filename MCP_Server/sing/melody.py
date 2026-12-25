"""The whole trip from samples to tuned notes, in seconds."""
import numpy as np

from .notes import split, tune
from .pitch import track


def sing_to_notes(mono, sr, key=None, in_tune_with_track=False):
    """Return ``(notes, tuning)``; each note has start, end, note, velocity and how far it moved."""
    midi, level = track(mono, sr)
    notes = split(midi, level)
    tuning = tune(notes, key, in_tune_with_track)
    if notes:
        top = np.percentile([n["level"] for n in notes], 90)
        for n in notes:
            n["velocity"] = int(np.clip(round(105 + 2.5 * (n["level"] - top)), 40, 120))
    return notes, tuning
