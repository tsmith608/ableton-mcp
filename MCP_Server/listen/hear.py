"""Measures a file and returns everything the sheet is written from."""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal
from scipy.ndimage import gaussian_filter1d

from ..ears import loudness
from ..ears.rhythm import pick_peaks
from ..ears.spectrum import analyze_spectrum
from ..ears.stereo import analyze_stereo
from ..ears.tonal import best_chord, frame_chroma, key_candidates
from ..samples import describe
from .events import bass_and_top, drum_steps, find_notes, note_name
from .grid import bar_starts, find_grid, novelty
from .sections import bar_table, find_sections

MAX_SECONDS = 15 * 60
MAX_FILE_BYTES = 1024 ** 3


def load(path):
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        raise ValueError(f"Audio file not found: {path}")
    if os.path.getsize(path) > MAX_FILE_BYTES:
        raise ValueError("Audio file is over 1 GB")
    try:
        info = sf.info(path)
        if info.frames / info.samplerate > MAX_SECONDS:
            raise ValueError("Audio is over 15 minutes; export a shorter part")
        x, sr = sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError as error:
        raise ValueError(f"Can't read {os.path.basename(path)} (wav, aiff, flac, ogg and mp3 work): {error}") from error
    x = np.nan_to_num(x[:, :2])
    if x.shape[0] < sr * 0.01 or not np.any(np.abs(x) > 1e-5):
        raise ValueError("The file is silent or empty")
    return x, sr


def _db(v):
    return 20 * np.log10(np.maximum(v, 1e-6))


def envelope(mono, sr, ms=5):
    n = max(1, int(sr * ms / 1000))
    usable = mono[:mono.size // n * n].reshape(-1, n)
    return np.sqrt((usable ** 2).mean(axis=1)), 1000 / ms


def metrics(x, sr):
    """Flat {name: number} for a stretch of audio; vocabulary.json refers to these names."""
    mono = x.mean(axis=1).astype(np.float64)
    level = loudness.measure(x, sr)
    spec = analyze_spectrum(mono, sr)
    out = {"lufs": level["integrated_lufs"], "peak_dbtp": level["true_peak_dbtp"], "crest_db": level["crest_db"],
           "loudness_range": level["loudness_range_lu"], "centroid_hz": spec["centroid_hz"],
           "tilt": spec["tilt_db_per_oct"]}
    if out["lufs"] is None:
        out["lufs"] = level["rms_dbfs"]
    bands = {b["name"]: -80.0 if b["db"] is None else max(b["db"], -80.0) for b in spec["bands"]}
    out.update(bands)
    # Bumps: how far a band stands above the line between its neighbours.
    out["low_mid_bump"] = bands["low_mid"] - (bands["bass"] + bands["mid"]) / 2
    out["presence_bump"] = bands["presence"] - (bands["mid"] + bands["brilliance"]) / 2
    out["low_end"] = float(10 * np.log10(10 ** (bands["sub"] / 10) + 10 ** (bands["bass"] / 10)))
    if x.shape[1] == 2:
        st = analyze_stereo(x.astype(np.float64), sr)
        out.update(width_db=st["width_db"], low_width_db=st["low_width_db"], correlation=st["correlation"])
    full, _, fps = novelty(mono, sr)
    onsets = pick_peaks(full, fps)
    out["hits_per_s"] = onsets.size / (mono.size / sr)
    env, efps = envelope(mono, sr)
    jumps = []
    for t in onsets / fps:
        i = int(t * efps)
        if i + 8 < env.size:
            before = env[max(0, i - 24):max(1, i - 4)].mean()
            jumps.append(min(40.0, _db(env[max(0, i - 2):i + 8].max()) - _db(before)))
    out["punch_db"] = float(np.percentile(jumps, 75)) if jumps else 0.0
    slow = env[:env.size // 10 * 10].reshape(-1, 10).mean(axis=1) if env.size >= 10 else env
    out["filled"] = float((_db(slow) > _db(np.percentile(slow, 95)) - 12).mean())
    f, _, z = signal.stft(mono, sr, nperseg=2048, noverlap=0)
    power = np.abs(z[(f > 200) & (f < min(12000, sr / 2))]) ** 2 + 1e-14
    loud = power.sum(axis=0) > 0.01 * np.percentile(power.sum(axis=0), 95)
    flat = np.exp(np.log(power).mean(axis=0)) / power.mean(axis=0)
    out["noisiness"] = float(np.median(flat[loud]))
    return {k: None if v is None else round(float(v), 3) for k, v in out.items()}


def pumping(mono, sr, grid):
    """How far the sound above the bass ducks on each beat and swells back (dB)."""
    sos = signal.butter(4, [400, min(6000, 0.45 * sr)], "band", fs=sr, output="sos")
    env, fps = envelope(signal.sosfilt(sos, mono), sr)
    n = int(mono.size / sr / grid["beat_s"])
    if n < 8:
        return None
    t = grid["offset_s"] + grid["beat_s"] * (np.arange(n)[:, None] + np.linspace(0, 1, 16, endpoint=False))
    beats = _db(np.interp(t, np.arange(env.size) / fps, env))
    beats = beats[beats.max(axis=1) > np.percentile(beats, 90) - 20]
    shape = np.median(beats, axis=0)
    # A swell climbs steadily after the hit; drums on the off-beat jump instead.
    climb = shape[3:14]
    steady = np.mean(np.diff(climb) > -0.3)
    biggest = np.diff(climb).max() / max(np.ptp(climb), 1e-9)
    return round(float(np.ptp(climb)), 1) if steady >= 0.9 and climb[-1] > climb[0] and biggest < 0.5 else 0.0


def pitch_track(mono, sr, n=4096):
    """Loudest low harmonic series per 20 ms frame, by normalised autocorrelation."""
    y = signal.sosfilt(signal.butter(2, [28, min(2500, 0.45 * sr)], "band", fs=sr, output="sos"), mono)
    hop, out = int(0.02 * sr), []
    top = np.abs(y).max()
    for s in range(0, max(1, y.size - n // 2), hop):
        w = y[s:s + n]
        if np.abs(w).max() < 0.03 * top:
            continue
        w = w - w.mean()
        size = 2 * n
        ac = np.fft.irfft(np.abs(np.fft.rfft(w, size)) ** 2)[:n]
        energy = np.cumsum(w[::-1] ** 2)[::-1]
        head = np.cumsum(w ** 2)
        lags = np.arange(int(sr / 2000), min(int(sr / 28), w.size - 1))
        norm = 2 * ac[lags] / (energy[lags] + head[w.size - 1 - lags] + 1e-12)
        good = signal.find_peaks(norm, height=0.8 * norm.max())[0] if lags.size > 3 else []
        if len(good):
            i = good[0]
            a, b, c = norm[i - 1:i + 2]
            shift = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c else 0
            out.append((s / sr, sr / (lags[i] + shift), float(norm[i])))
    return out


def single_sound(x, sr, m):
    """Describe one hit or one held note: envelope, pitch, noise, and a guess at what it is."""
    mono = x.mean(axis=1).astype(np.float64)
    env, fps = envelope(mono, sr, 2)
    env = gaussian_filter1d(env, 1)
    top = int(np.argmax(env))
    start = int(np.flatnonzero(env > 0.1 * env[top])[0])
    nearly = start + int(np.argmax(env[start:top + 1] >= 0.8 * env[top]))
    after = env[top:]
    def below(db):
        last = np.flatnonzero(after > env[top] * 10 ** (db / 20))[-1]
        return None if last >= after.size - 2 else round((last + 1) / fps * 1000)
    out = {"attack_ms": round((nearly - start) / fps * 1000), "decay_20db_ms": below(-20), "decay_40db_ms": below(-40)}
    track = [p for p in pitch_track(mono, sr) if p[2] > 0.85]
    if len(track) >= 3:
        settled = float(np.median([p[1] for p in track[len(track) // 3:]]))
        midi = 69 + 12 * np.log2(settled / 440)
        spread = np.std([12 * np.log2(p[1] / settled) for p in track[len(track) // 3:]])
        if spread < 1.5:
            out.update(pitch_hz=round(settled, 1), note=note_name(round(midi)), cents=round(100 * (midi - round(midi))))
            glide = 12 * np.log2(track[0][1] / settled)
            if glide > 1.5:
                out["falls_semitones"] = round(float(glide), 1)
    short = (out["decay_20db_ms"] or 9999) < 700 and out["attack_ms"] < 30
    noisy = m["noisiness"] > 0.15
    guess = None
    if short and m["low_end"] > -3 and (out.get("pitch_hz") or 60) < 130:
        guess = "kick"
    elif short and noisy and (m["brilliance"] > -6 or m["air"] > -6) and m["low_mid"] < -15:
        guess = "hi-hat or other cymbal"
    elif short and noisy:
        guess = "snare or clap"
    elif short and "note" in out:
        guess = "pluck, tom or tuned percussion"
    elif m["low_end"] > -3 and "note" in out:
        guess = "bass or 808"
    elif noisy:
        guess = "noise, crash or riser"
    elif "note" in out:
        guess = "held note"
    out["guess"] = guess or "not sure"
    return out


def hear(path, bpm=None, first_downbeat_s=None):
    path = os.path.abspath(os.path.expanduser(path))
    if bpm is not None and not 40 <= bpm <= 250:
        raise ValueError("bpm must be 40..250")
    stamp = os.stat(path).st_mtime_ns if os.path.isfile(path) else 0
    return _hear(path, bpm, first_downbeat_s, stamp)


@lru_cache(maxsize=8)
def _hear(path, bpm, first_downbeat_s, _stamp):
    x, sr = load(path)
    mono = x.mean(axis=1).astype(np.float64)
    if np.sqrt(np.mean(mono ** 2)) < 0.05 * np.sqrt(np.mean(x ** 2)):
        mono = x[:, 0].astype(np.float64)  # left and right cancel; still describe something
    seconds = mono.size / sr
    named_bpm, named_key = describe(Path(path))
    out = {"file": os.path.basename(path), "path": path, "seconds": seconds, "sr": sr, "channels": x.shape[1],
           "named_bpm": named_bpm, "named_key": named_key, "metrics": metrics(x, sr), "grid": None}
    chroma, times = frame_chroma(mono, sr)
    out["keys"] = key_candidates(chroma.sum(axis=0))
    hits = out["metrics"]["hits_per_s"] * seconds
    if seconds < 8 and hits <= 2 and bpm is None:
        out["kind"] = "one sound"
        out["sound"] = single_sound(x, sr, out["metrics"])
        return out

    grid = find_grid(mono, sr, bpm, first_downbeat_s, named_bpm)
    out["kind"] = "loop or short clip" if seconds < 40 else "full piece"
    try:
        out["notes"] = find_notes(mono, sr)
    except ImportError:
        out["notes"] = None
    if grid is None:
        return out
    out["grid"] = grid
    out["bars"] = bars = bar_starts(grid, seconds)
    out["metrics"]["pump_db"] = pumping(mono, sr, grid)
    out["drums"] = drum_steps(mono, sr, bars)
    out["chords"] = []
    for a, b in zip(bars[:-1], bars[1:]):
        chosen = (times >= a) & (times < b)
        out["chords"].append(best_chord(chroma[chosen].sum(axis=0)) if chosen.any() else (None, 0.0))
    if out["notes"] is not None:
        out["bass"], out["top"] = bass_and_top(out["notes"])
    out["table"] = table = bar_table(x, sr, bars, out["drums"])
    out["sections"] = find_sections(table)
    for s in out["sections"]:
        a, b = (int(max(0, bars[i]) * sr) for i in (s["start"], s["end"]))
        s["metrics"] = metrics(x[a:b], sr) if b - a > 0.2 * sr and np.any(np.abs(x[a:b]) > 1e-5) else None
    quiet = envelope(mono, sr, 20)[0] < 10 ** (-55 / 20)
    edges = np.flatnonzero(np.diff(np.r_[0, quiet.astype(int), 0]))
    out["gaps"] = [(a / 50, b / 50) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 10 and a > 0 and b < quiet.size]
    return out
