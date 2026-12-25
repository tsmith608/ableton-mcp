"""Drum hits and notes."""
import math
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from ..ears._dsp import next_pow2
from ..ears.rhythm import spectral_flux
from ..ears.tonal import NOTE_NAMES

DRUM_BANDS = {"kick": (30, 110), "body": (150, 1200), "snare": (1500, 5500), "hat": (8000, 16000)}
MODEL = Path(__file__).parent / "model" / "basic_pitch.onnx"
MODEL_SR, MODEL_HOP, MODEL_WINDOW = 22050, 256, 43844


def note_name(midi):
    """Ableton's octave numbers: MIDI 60 is C3."""
    return f"{NOTE_NAMES[int(midi) % 12]}{int(midi) // 12 - 2}"


def drum_steps(mono, sr, bars):
    """Strength (0..1) of kick, snare and hat hits on each 16th: {name: (bars, 16)}."""
    hop = int(round(sr / 200))
    fps = sr / hop
    env = {}
    for name, (lo, hi) in DRUM_BANDS.items():
        hi = min(hi, sr / 2 - 1)
        if lo >= hi:
            env[name] = np.zeros(mono.size // hop + 1)
            continue
        size = next_pow2((0.04 if name == "kick" else 0.012) * sr)
        flux = spectral_flux(mono, sr, size, hop, lo, hi)
        # A drum is a sudden jump, so remove the level that sustained sound keeps up.
        flux = np.maximum(flux - gaussian_filter1d(flux, 0.12 * fps), 0)
        env[name] = maximum_filter1d(flux, max(3, int(0.05 * fps)))
    n = len(bars) - 1
    step = (bars[1] - bars[0]) / 16
    times = bars[0] + step * np.arange(n * 16)
    out = {}
    at = lambda name: np.interp(times, np.arange(env[name].size) / fps, env[name], left=0, right=0)
    raw = {name: at(name) for name in env}
    for name in ("kick", "snare", "hat"):
        top = np.percentile(raw[name], 97)
        out[name] = np.clip(raw[name] / top, 0, 1) if top > 0.05 else np.zeros_like(times)
    # Bass notes move the low band but have no click above it.
    body = raw["body"] / max(np.percentile(raw["body"], 97), 1e-9)
    out["kick"] = np.where(body > 0.12, out["kick"], 0)
    # A hat leaks a little into the snare band, a snare fills the band below as well.
    out["snare"] = np.where((body > 0.12) & (raw["snare"] > 0.35 * raw["hat"]), out["snare"], 0)
    return {k: v.reshape(n, 16) for k, v in out.items()}


def pattern(steps, threshold=0.45):
    """One typical bar: x nearly always, o sometimes, . rarely."""
    share = (steps >= threshold).mean(axis=0)
    text = "".join("x" if s >= 0.7 else "o" if s >= 0.3 else "." for s in share)
    return " ".join(text[i:i + 4] for i in range(0, 16, 4))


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


def in_bars(notes, bars):
    """Notes per bar as (sixteenth 0..15, name), rounded to the nearest 16th."""
    step = (bars[1] - bars[0]) / 16
    out = [[] for _ in range(len(bars) - 1)]
    for start, end, midi, _ in notes:
        k = int(round((start - bars[0]) / step))
        if 0 <= k < 16 * len(out):
            out[k // 16].append((k % 16, note_name(midi), max(1, int(round((end - start) / step)))))
    return out
