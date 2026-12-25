"""The whole trip: a recording of someone singing to tuned notes on the beat."""
import numpy as np

from ..voice import fit_grid, load_recording
from .notes import note_name, split, tune
from .pitch import track

MAX_SECONDS = 180


def sing_to_notes(mono, sr, key=None, in_tune_with_track=False):
    """Return ``(notes, tuning)`` with times in seconds and exactly as sung."""
    midi, level = track(mono, sr)
    notes = split(midi, level)
    tuning = tune(notes, key, in_tune_with_track)
    if notes:
        top = np.percentile([n["level"] for n in notes], 90)
        for n in notes:
            n["velocity"] = int(np.clip(round(105 + 2.5 * (n["level"] - top)), 40, 120))
    return notes, tuning


def _positions(notes, bpm):
    """Each note's exact start in beats, the tempo, and how the grid was found."""
    starts = np.array([n["start"] for n in notes])
    lengths = np.array([n["end"] - n["start"] for n in notes])
    if len(notes) < 3:
        tempo = bpm or 120.0
        return (starts - starts[0]) * tempo / 60, tempo, 4, None, []
    grid = fit_grid(starts, weights=np.sqrt(np.clip(lengths, 0.05, 1)), bpm=bpm)
    return grid.beats, grid.bpm, grid.steps_per_beat, grid.fit, grid.alternatives


def _snap(notes, beats, tempo, steps):
    """Put notes on the grid, one at a time, with none overlapping."""
    placed = []
    for n, beat in sorted(zip(notes, beats), key=lambda pair: pair[1]):
        step = max(0, round(beat * steps))
        length = max(1, round((n["end"] - n["start"]) * tempo / 60 * steps))
        if placed and step <= placed[-1][0]:
            step = placed[-1][0] + 1  # two quick notes landed on one line
        placed.append([step, length, n])
    for this, following in zip(placed, placed[1:]):
        this[1] = min(this[1], following[0] - this[0])
    return [_note(n, step / steps, length / steps) for step, length, n in placed]


def _note(n, start, duration):
    return {"pitch": n["note"], "start_time": round(float(start), 4), "duration": round(float(duration), 4),
            "velocity": n["velocity"]}


def transcribe_melody(path, bpm=None, key=None, in_tune_with_track=False, octaves=0):
    """Turn a recording of one voice into MIDI-ready notes.

    ``notes`` are on the grid and ``performance`` keeps the timing as sung; both
    have times in beats. ``unsure`` lists notes sung about halfway between two
    pitches, with the other pitch it could have been.
    """
    mono, sr = load_recording(path)
    if mono.size > MAX_SECONDS * sr:
        raise ValueError(f"Sing for {MAX_SECONDS // 60} minutes at most")
    sung, tuning = sing_to_notes(mono, sr, key, in_tune_with_track)
    if not sung:
        raise ValueError("No sung notes found. Record one voice on its own, close to the microphone")
    for n in sung:
        n["note"] = int(np.clip(n["note"] + 12 * octaves, 0, 127))
    beats, tempo, steps, fit, alternatives = _positions(sung, bpm)
    if bpm:
        tempo = float(bpm)  # the grid follows the singer; the clip plays at the asked tempo
    notes = _snap(sung, beats, tempo, steps)
    first = min(0.0, float(beats.min()))
    performance = [_note(n, b - first, (n["end"] - n["start"]) * tempo / 60) for n, b in zip(sung, beats)]
    end = max(n["start_time"] + n["duration"] for n in notes)
    unsure = []
    for i, n in enumerate(sung):
        if abs(n["residual"]) > 0.3:
            other = n["note"] + (1 if n["residual"] > 0 else -1)
            unsure.append({"index": i, "chosen": note_name(n["note"]), "or": note_name(other)})
    return {"bpm": round(tempo, 2), "tempo_given": bpm is not None, "other_tempos": alternatives,
            "timing_fit": None if fit is None else round(fit, 2), "steps_per_beat": steps, **tuning,
            "bars": int(np.ceil(round(end / 4, 6))), "names": " ".join(note_name(n["pitch"]) for n in notes),
            "notes": notes, "performance": performance, "unsure": unsure}
