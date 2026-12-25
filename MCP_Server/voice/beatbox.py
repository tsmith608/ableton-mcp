"""Beatboxing in, drum pattern out.

1. **Hits**: spectral flux finds candidates; breaths (slow rise) and noise
   are dropped. "Psh" and "ts" are one hit each, not two.
2. **Which drum**: each hit is described by how its energy is spread over
   frequency and how long it rings. A generic idea of a mouth kick, snare,
   closed hat and open hat is the starting point, and is then pulled toward
   the sounds this person makes in this take (MAP-EM on a Gaussian mixture).
   A ``teach`` recording replaces the generic idea with their own sounds.
3. **Grid**: see ``timing``. Swing is measured and kept.
4. **Loop**: repeats of the pattern vote, so one fluffed hit does not matter.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy import signal

from ..ears.rhythm import pick_peaks, spectral_flux
from .recording import load_recording
from .timing import fit_grid

DRUMS = ("kick", "snare", "hat", "open_hat")
PITCH = {"kick": 36, "snare": 38, "hat": 42, "open_hat": 46}  # Ableton Drum Rack / General MIDI
ACCENT = {"kick": "low", "snare": "back", "hat": "", "open_hat": ""}

BANDS = np.array([50, 150, 300, 700, 1500, 3000, 5500, 9000, 16000])
MERGE_S = 0.075  # two attacks closer than this are one mouth sound
SPLIT_S = 2.0  # a pause this long separates takes

# Features: share of energy per band (dB relative to the loudest band, floored
# at -40 and scaled by 10), then ring time in units of 50 ms.
GENERIC_MEAN = np.array([
    [0.0, -0.5, -1.2, -1.8, -2.3, -2.8, -3.4, -3.8, 1.6],  # kick
    [-2.2, -1.5, -1.0, -0.6, -0.2, -0.3, -0.7, -1.4, 2.2],  # snare
    [-3.8, -3.7, -3.4, -2.8, -1.8, -0.8, -0.1, -0.4, 1.0],  # hat
    [-3.8, -3.7, -3.4, -2.8, -1.8, -0.8, -0.1, -0.4, 4.0],  # open hat
])
SPREAD = np.array([1.0, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 1.0, 0.9])
PRIOR_HITS = 3.0  # how many hits the generic sound is worth against this take's own


def find_hits(x: np.ndarray, sr: int) -> List[Dict]:
    """Every percussive attack: ``time``, ``level_db`` and ``features``."""
    x = signal.sosfiltfilt(signal.butter(2, 45, "high", fs=sr, output="sos"), x)
    peak = np.abs(x).max()
    if peak < 1e-4:
        return []
    x = x / peak
    hop = int(round(0.005 * sr))
    flux = spectral_flux(x, sr, 1024, hop, 60.0, 16000.0)
    coarse = pick_peaks(flux, sr / hop) * hop / sr

    win = max(1, int(0.004 * sr))
    env = np.sqrt(np.maximum(np.convolve(x ** 2, np.ones(win) / win, "same"), 1e-12))
    room = max(float(np.percentile(env, 10)), 1e-5)
    f, _, spec = signal.stft(x, sr, nperseg=1024, noverlap=1024 - hop, boundary="zeros")
    power = np.abs(spec) ** 2
    quiet = np.percentile(power, 10, axis=1)

    hits: List[Dict] = []
    for i, c in enumerate(coarse):
        until = coarse[i + 1] if i + 1 < coarse.size else c + 0.5
        a = max(0, int((c - 0.03) * sr))
        b = min(env.size, int(min(c + 0.07, max(until - 0.01, c + 0.03)) * sr))
        if b - a < win:
            continue
        top = a + int(np.argmax(env[a:b]))
        base = env[a:top + 1].min()
        if env[top] < 4 * room or env[top] < 1.6 * base:
            continue
        rising = env[a:top + 1]
        above = lambda share: top - np.flatnonzero(rising[::-1] < base + share * (env[top] - base))[0]
        start, near_top = above(0.25), above(0.8)
        if (near_top - start) / sr > 0.035:
            continue  # breaths and vowels swell; drums do not
        hits.append({"time": start / sr, "level": float(env[top]), "end": until})

    merged: List[Dict] = []
    for h in hits:
        if merged and h["time"] - merged[-1]["time"] < MERGE_S:
            merged[-1]["level"] = max(merged[-1]["level"], h["level"])
            merged[-1]["end"] = h["end"]
        else:
            merged.append(h)
    if not merged:
        return []
    typical = np.median([h["level"] for h in merged])
    merged = [h for h in merged if h["level"] > 0.04 * typical]

    for i, h in enumerate(merged):
        t = h["time"]
        until = merged[i + 1]["time"] if i + 1 < len(merged) else t + 0.5
        lo = int(round(t * sr / hop))
        hi = max(lo + 3, int(min(t + 0.1, until - 0.01) * sr / hop))
        body = np.maximum(power[:, lo:hi].mean(axis=1) - quiet, 0)
        bands = np.array([body[(f >= p) & (f < q)].sum() for p, q in zip(BANDS[:-1], BANDS[1:])])
        db = np.clip(10 * np.log10(bands / max(bands.max(), 1e-15) + 1e-9), -40, 0) / 10
        tail = env[int(t * sr):int(min(until - 0.01, t + 0.5) * sr)]
        loud = np.flatnonzero(tail > max(0.12 * h["level"], 2 * room))
        ring = loud[-1] / sr if loud.size else 0.0
        h["features"] = np.append(db, min(ring, 0.25) / 0.05)
        h["level_db"] = 20 * np.log10(h["level"])
    return merged


def name_hits(features: np.ndarray, taught: Optional[Dict[str, np.ndarray]] = None):
    """Drum name and confidence for each row of ``features``."""
    mean, pull = GENERIC_MEAN.copy(), np.full(len(DRUMS), PRIOR_HITS)
    allowed = np.ones(len(DRUMS), dtype=bool)
    if taught:
        for k, drum in enumerate(DRUMS):
            if drum in taught:
                mean[k], pull[k] = taught[drum].mean(axis=0), 4 * len(taught[drum])
            else:
                allowed[k] = False
    share = np.where(allowed, 1.0, 0.0) / allowed.sum()
    start = mean.copy()
    for _ in range(15):
        dist = (((features[:, None, :] - mean[None]) / SPREAD) ** 2).sum(axis=2)
        logp = -0.5 * dist + np.log(np.maximum(share, 1e-12))
        resp = np.exp(logp - logp.max(axis=1, keepdims=True))
        resp /= resp.sum(axis=1, keepdims=True)
        count = resp.sum(axis=0)
        mean = (pull[:, None] * start + resp.T @ features) / (pull + count)[:, None]
        share = np.where(allowed, count + 1.0, 0.0)
        share /= share.sum()
    best = resp.argmax(axis=1)
    return [DRUMS[k] for k in best], resp.max(axis=1)


def learn_sounds(x: np.ndarray, sr: int, order: Sequence[str] = ("kick", "snare", "hat")) -> Dict[str, np.ndarray]:
    """Read a teaching take: each drum in ``order``, the same number of times each."""
    hits = find_hits(x, sr)
    if not hits or len(hits) % len(order):
        raise ValueError(f"Heard {len(hits)} sounds, which does not divide evenly between {', '.join(order)}")
    n = len(hits) // len(order)
    feats = np.array([h["features"] for h in hits])
    return {drum: feats[i * n:(i + 1) * n] for i, drum in enumerate(order)}


def _longest_take(hits: List[Dict]) -> List[Dict]:
    takes = [[hits[0]]]
    for h in hits[1:]:
        if h["time"] - takes[-1][-1]["time"] > SPLIT_S:
            takes.append([])
        takes[-1].append(h)
    return max(takes, key=len)


def _find_loop(hits: List[Dict], bar: int) -> Dict:
    """Shortest pattern of 1, 2 or 4 bars that explains the take, by vote."""
    events = {(h["step"], h["drum"]) for h in hits}
    last = max(s for s, _ in events)
    bars = int(np.ceil((last + 1) / bar))
    choices = []
    for size in (1, 2, 4):
        if size > bars:
            break
        length = size * bar
        # Partial final repeats only vote on the part that was played.
        votes = {(s, d) for s, d in ((s % length, d) for s, d in events)}
        kept, wrong = set(), 0
        for s, d in votes:
            chances = int((last - s) // length + 1)
            played = sum((s + r * length, d) in events for r in range(chances))
            if 2 * played >= chances and (played > 1 or chances == 1 or 2 * played > chances):
                kept.add((s, d))
                wrong += chances - played
            else:
                wrong += played
        choices.append({"bars": size, "events": kept, "agreement": 1 - wrong / max(1, len(events)),
                        "repeats": (last + 1) / length})
    best = choices[0]
    for c in choices[1:]:
        # A longer loop has fewer repeats to disagree, so ask for a real gain.
        if c["agreement"] > best["agreement"] + 0.08:
            best = c
    return best


def _velocity(hits: List[Dict]) -> None:
    for drum in DRUMS:
        same = [h for h in hits if h["drum"] == drum]
        if same:
            mid = np.median([h["level_db"] for h in same])
            for h in same:
                h["velocity"] = int(np.clip(round(100 + 2.5 * (h["level_db"] - mid)), 40, 127))


def transcribe(path=None, bpm: Optional[float] = None, teach=None, teach_order: Sequence[str] = ("kick", "snare", "hat"),
               samples: Optional[np.ndarray] = None, sr: Optional[int] = None) -> Dict:
    """Turn a beatbox recording into drum notes.

    Returns ``bpm``, ``fit``, ``swing_percent``, ``loop`` (clean, repeated
    pattern: ``bars``, ``notes``, ``text``), ``performance`` (everything as
    played, with the original timing) and ``hits``.
    """
    if samples is None:
        samples, sr = load_recording(path)
    taught = learn_sounds(*load_recording(teach), teach_order) if teach is not None else None
    hits = find_hits(samples, sr)
    if len(hits) < 3:
        raise ValueError(f"Only heard {len(hits)} drum sounds")
    names, sure = name_hits(np.array([h["features"] for h in hits]), taught)
    for h, name, p in zip(hits, names, sure):
        h["drum"], h["confidence"] = name, float(p)
    hits = _longest_take(hits)
    if len(hits) < 3:
        raise ValueError("The drum sounds are too far apart to form a beat")

    levels = np.array([h["level"] for h in hits])
    grid = fit_grid([h["time"] for h in hits], np.sqrt(levels), bpm, [ACCENT[h["drum"]] for h in hits])
    spb = grid.steps_per_beat
    steps = np.round(grid.positions).astype(int)
    late = grid.positions - steps
    swing = 50.0
    if spb == 4:
        odd, even = late[steps % 2 == 1], late[steps % 2 == 0]
        if odd.size >= 3 and even.size >= 3:
            swing = 50 + 50 * float(np.median(odd) - np.median(even))
        swing = swing if swing >= 53 else 50.0
    late_step = (swing - 50) / 50
    for h, s, exact in zip(hits, steps, grid.positions):
        h["step"], h["beat"] = int(s), float(exact / spb)
    _velocity(hits)

    loop = _find_loop(hits, 4 * spb)
    length = loop["bars"] * 4 * spb
    notes = []
    for s, drum in sorted(loop["events"]):
        same = [h["velocity"] for h in hits if h["drum"] == drum and h["step"] % length == s]
        start = (s + (late_step if spb == 4 and s % 2 else 0)) / spb
        notes.append({"pitch": PITCH[drum], "start_time": round(start, 4), "duration": round(1 / spb, 4),
                      "velocity": int(np.median(same))})
    return {
        "bpm": round(grid.bpm, 1),
        "other_tempos": grid.alternatives,
        "fit": round(grid.fit, 2),
        "drift_percent": round(grid.drift_percent, 1),
        "steps_per_beat": spb,
        "swing_percent": round(swing),
        "loop": {"bars": loop["bars"], "agreement": round(loop["agreement"], 2),
                 "repeats": round(loop["repeats"], 1), "notes": notes,
                 "text": draw(loop["events"], loop["bars"], spb)},
        "performance": [{"pitch": PITCH[h["drum"]], "start_time": round(max(0.0, h["beat"]), 4),
                         "duration": round(1 / spb, 4), "velocity": h["velocity"]} for h in hits],
        "hits": [{"time": round(h["time"], 3), "drum": h["drum"], "step": h["step"],
                  "confidence": round(h["confidence"], 2)} for h in hits],
    }


def draw(events, bars: int, spb: int) -> str:
    """The pattern as text, one row per drum."""
    beat = "1e&a2e&a3e&a4e&a" if spb == 4 else "1ta2ta3ta4ta"
    rows = [" " * 9 + "|".join([beat] * bars)]
    for drum in reversed(DRUMS):
        if any(d == drum for _, d in events):
            cells = "".join("x" if (s, drum) in events else "." for s in range(bars * 4 * spb))
            size = 4 * spb
            rows.append(f"{drum:<9}" + "|".join(cells[i:i + size] for i in range(0, len(cells), size)))
    return "\n".join(rows)
