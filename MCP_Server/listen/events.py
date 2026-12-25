"""Drum hits and notes."""
import math
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d

from ..ears.tonal import NOTE_NAMES

# name: (low Hz, high Hz, first ms, last ms after the hit)
DRUM_BANDS = {"kick": (30, 110, 5, 60), "knock": (200, 2000, 0, 15), "body": (150, 1200, 10, 50),
              "snare": (1500, 5500, 25, 80), "hat": (8000, 16000, 10, 30)}
MODEL = Path(__file__).parent / "model" / "basic_pitch.onnx"
MODEL_SR, MODEL_HOP, MODEL_WINDOW = 22050, 256, 43844


def note_name(midi):
    """Ableton's octave numbers: MIDI 60 is C3."""
    return f"{NOTE_NAMES[int(midi) % 12]}{int(midi) // 12 - 2}"


def _jump(mono, sr, lo, hi, first_ms, last_ms):
    """How much louder a band is just after each 5 ms frame than just before it.

    Looking a little after the hit separates drums by length: the click of a
    kick reaches the snare and hat bands too, but is gone within a few ms.
    """
    hi = min(hi, 0.48 * sr)
    n = int(0.005 * sr)
    if lo >= hi:
        return np.zeros(mono.size // n), np.zeros(mono.size // n)
    y = signal.sosfilt(signal.butter(4, [lo, hi], "band", fs=sr, output="sos"), mono)
    y = y[:y.size // n * n].reshape(-1, n)
    energy = np.concatenate([[0], np.cumsum((y ** 2).mean(axis=1))])
    i = np.arange(y.shape[0])
    def level(a, b):
        start, end = np.clip(i + a, 0, i.size), np.clip(i + b, 0, i.size)
        return np.sqrt(np.maximum(energy[end] - energy[start], 0) / np.maximum(end - start, 1))
    after, before = level(first_ms // 5, last_ms // 5), level(-8, -1)
    return np.where(after > 1.6 * before, after - before, 0), after


def drum_steps(mono, sr, bars, steps=16):
    """Strength (0..1) of kick, snare and hat hits on each 16th: {name: (bars, steps)}."""
    n = len(bars) - 1
    times = bars[0] + (bars[1] - bars[0]) / steps * np.arange(n * steps)
    frame = int(0.005 * sr) / sr
    def on_steps(jump):
        jump = maximum_filter1d(jump, 9)  # accept hits up to 20 ms off the grid
        return np.interp(times, np.arange(jump.size) * frame, jump, left=0, right=0)
    raw = {name: on_steps(_jump(mono, sr, *spec)[0]) for name, spec in DRUM_BANDS.items()}
    whole = np.sqrt(np.mean(mono ** 2))
    out = {}
    for name in ("kick", "snare", "hat"):
        top = np.percentile(raw[name], 98.5)
        out[name] = np.clip(raw[name] / top, 0, 1) if top > 0.01 * whole else np.zeros_like(times)
    top = max(np.percentile(raw["body"], 98.5), 1e-9)
    # Bass notes move the low band but have no knock above it; a hat has no body.
    out["kick"] = np.where(raw["knock"] > 0.1 * max(np.percentile(raw["knock"], 98.5), 1e-9), out["kick"], 0)
    out["snare"] = np.where((raw["body"] > 0.05 * top) & (raw["snare"] > 0.3 * raw["hat"]), out["snare"], 0)
    # Snares reach the hat band too, so a hat under one only counts when it is strong.
    out["hat"] = np.where((out["snare"] > 0.45) & (out["hat"] < 0.8), 0, out["hat"])
    return {k: v.reshape(n, steps) for k, v in out.items()}


def pattern(steps, threshold=0.45):
    """One typical bar: x nearly always, o sometimes, . rarely."""
    share = (steps >= threshold).mean(axis=0)
    text = "".join("x" if s >= 0.7 else "o" if s >= 0.3 else "." for s in share)
    return " ".join(text[i:i + 4] for i in range(0, len(text), 4))


def find_notes(mono, sr, onset_threshold=0.5, frame_threshold=0.3, min_note_s=0.09):
    """Notes as (start_s, end_s, midi, strength), from Spotify's Basic Pitch model."""
    import onnxruntime

    g = math.gcd(int(sr), MODEL_SR)
    y = signal.resample_poly(mono, MODEL_SR // g, int(sr) // g).astype(np.float32)
    overlap = 30  # frames shared by neighbouring windows
    hop = MODEL_WINDOW - overlap * MODEL_HOP
    padded = np.concatenate([np.zeros(overlap * MODEL_HOP // 2, np.float32), y])
    count = math.ceil(padded.size / hop)
    padded = np.pad(padded, (0, count * hop + MODEL_WINDOW - padded.size))
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    session = onnxruntime.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    frames, onsets = [], []
    for s in range(0, count, 16):
        batch = np.stack([padded[i * hop:i * hop + MODEL_WINDOW] for i in range(s, min(count, s + 16))])[..., None]
        f, o = session.run(["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"], {name: batch})
        trim = overlap // 2
        frames.append(f[:, trim:-trim].reshape(-1, 88))
        onsets.append(o[:, trim:-trim].reshape(-1, 88))
    # Each trimmed window holds 142 frames but advances by hop samples, so keep real time.
    frames, onsets = np.concatenate(frames), np.concatenate(onsets)
    per_window = frames.shape[0] // count
    seconds = lambda i: (i // per_window) * hop / MODEL_SR + (i % per_window) * MODEL_HOP / MODEL_SR

    peaks = (onsets >= onset_threshold) & (onsets >= np.roll(onsets, 1, 0)) & (onsets > np.roll(onsets, -1, 0))
    left = frames.copy()
    notes = []
    for i, p in sorted(zip(*np.nonzero(peaks)), reverse=True):
        j, quiet = i + 1, 0
        while j < left.shape[0] and quiet < 11:
            quiet = quiet + 1 if left[j, p] < frame_threshold else 0
            j += 1
        j -= quiet
        start, end = seconds(i), seconds(j)
        if end - start < min_note_s:
            continue
        strength = float(frames[i:j, p].mean())
        left[i:j, max(0, p - 1):p + 2] = 0
        if start < mono.size / sr:
            notes.append((round(start, 3), round(min(end, mono.size / sr), 3), int(p) + 21, round(strength, 2)))
    return sorted(notes)


def one_line(notes, lowest):
    """Keep one note at a time: the lowest (bass) or the highest (top line)."""
    kept = []
    for note in sorted(notes, key=lambda n: (round(n[0] / 0.05), n[2] if lowest else -n[2])):
        if kept and note[0] - kept[-1][0] < 0.05:
            continue
        kept.append(note)
    return kept


def bass_and_top(notes):
    """Split detected notes into a bass line (below C2) and the top line above it."""
    bass = one_line([n for n in notes if n[2] < 48], True)
    # Drop overtones: an octave or octave+fifth above a bass note that starts with it.
    def overtone(n):
        return any(abs(b[0] - n[0]) < 0.06 and n[2] - b[2] in (12, 19, 24, 28, 31, 36) and n[3] < b[3] for b in bass)
    top = one_line([n for n in notes if n[2] >= 55 and not overtone(n)], False)
    return bass, top


def in_bars(notes, bars, steps=16):
    """Notes per bar as (step, name, length), rounded to the nearest 16th."""
    step = (bars[1] - bars[0]) / steps
    out = [[] for _ in range(len(bars) - 1)]
    for start, end, midi, _ in notes:
        k = int(round((start - bars[0]) / step))
        if 0 <= k < steps * len(out):
            out[k // steps].append((k % steps, note_name(midi), max(1, int(round((end - start) / step)))))
    return out


def typical_bars(bar_notes, length=None):
    """The repeating phrase in a part: (bars, share of notes that repeat), or None.

    A note counts when it returns at the same step in at least half of the
    repeats, which removes most detection mistakes.
    """
    keys = [{(k, name) for k, name, _ in bar} for bar in bar_notes]
    best = None
    for size in ([length] if length else (1, 2, 4, 8)):
        repeats = len(keys) // size
        if repeats < 2:
            continue
        phrase, kept, total = [], 0, 0
        for p in range(size):
            group = keys[p:repeats * size:size]
            sizes = {}
            for bar in bar_notes[p:repeats * size:size]:
                for k, name, long in bar:
                    sizes.setdefault((k, name), []).append(long)
            common = sorted(key for key, v in sizes.items() if sum(key in g for g in group) >= max(2, repeats / 2))
            phrase.append([(k, name, int(np.median(sizes[k, name]))) for k, name in common])
            kept += sum(len(g & set(common)) for g in group)
            total += sum(map(len, group))
        share = kept / total if total else 0
        if share >= 0.55 and (best is None or share > best[1] + 0.12):
            best = (phrase, share)
    return best
