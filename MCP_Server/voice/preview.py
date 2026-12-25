"""Render drum notes with plain synthesised drums, to hear a result without a DAW."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy import signal


def _sounds(sr: int) -> Dict[int, np.ndarray]:
    rng = np.random.default_rng(0)
    t = np.arange(int(0.4 * sr)) / sr
    noise = rng.normal(size=t.size)
    high = lambda f: signal.sosfilt(signal.butter(4, f, "high", fs=sr, output="sos"), noise)
    kick = np.sin(2 * np.pi * np.cumsum(48 + 130 * np.exp(-t / 0.025)) / sr) * np.exp(-t / 0.11)
    snare = 0.5 * np.sin(2 * np.pi * 185 * t) * np.exp(-t / 0.06) + 0.22 * high(1500) * np.exp(-t / 0.07)
    return {36: kick, 38: snare, 42: 0.16 * high(7000) * np.exp(-t / 0.02), 46: 0.16 * high(7000) * np.exp(-t / 0.13)}


def render(notes: List[Dict], bpm: float, beats: float, sr: int = 44100, repeats: int = 1) -> np.ndarray:
    """Mono audio of ``notes`` (times in beats), ``beats`` long, played ``repeats`` times."""
    sounds, beat = _sounds(sr), 60 / bpm
    out = np.zeros(int((beats * repeats * beat + 0.5) * sr))
    for r in range(repeats):
        for note in notes:
            i = int((note["start_time"] + r * beats) * beat * sr)
            y = sounds[note["pitch"]] * note["velocity"] / 127
            out[i:i + y.size] += y[:out.size - i]
    return 0.85 * out / max(np.abs(out).max(), 1e-9)
