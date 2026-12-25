"""Find the tempo and beat grid behind a list of event times.

People drift, so the grid is not one fixed tempo: it starts from the best
steady tempo and then follows the performance. ``fit_grid`` tries many tempos
and keeps the one whose 16ths sit closest to the events, judged against the
size of a 16th. That stops very fast tempos from winning just because their
grid lines are everywhere. A mild preference for 75 to 160 BPM settles the
half-time or double-time question, which has no single right answer;
``Grid.alternatives`` keeps the runners-up.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

TEMPO_RANGE = (60.0, 190.0)
CHANCE = 1 / np.sqrt(12)  # rms distance to a grid line, in steps, for random times

HUMAN_S = 0.012  # timing scatter of an ordinary performance
FOLLOW_S = 2.5  # how quickly the grid may follow a tempo change


@dataclass
class Grid:
    bpm: float
    steps_per_beat: int  # 4 = 16ths, 3 = triplets
    positions: np.ndarray  # each event's exact place, in steps from bar 1 beat 1
    fit: float  # 1 = every event on the grid, 0 = no better than chance
    drift_percent: float  # how far the tempo wandered, highest to lowest
    alternatives: List[float] = field(default_factory=list)

    @property
    def beats(self) -> np.ndarray:
        return self.positions / self.steps_per_beat


def _follow(times: np.ndarray, period: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign events to whole steps while tracking tempo.

    Returns ``(steps, exact positions in steps, local step length)``.
    """
    # Walk forward, nudging phase and period toward what was played.
    steps = np.zeros(times.size)
    line, step, p = times[0], 0, period
    for i, t in enumerate(times[1:], 1):
        n = round((t - line) / p)
        error = t - (line + n * p)
        step += n
        line += n * p + 0.35 * error
        if n:
            p = np.clip(p + 0.08 * error / max(n, 2), 0.94 * period, 1.06 * period)
        steps[i] = step
    # Then smooth: around each event, fit a straight line through its neighbours.
    w = np.exp(-0.5 * ((times[:, None] - times[None]) / FOLLOW_S) ** 2)
    w /= w.sum(axis=1, keepdims=True)
    mt = w @ times
    for _ in range(3):
        ms = w @ steps
        var = w @ steps ** 2 - ms ** 2
        slope = np.where(var > 1, (w @ (steps * times) - ms * mt) / np.maximum(var, 1e-9), period)
        local = np.clip(slope, 0.9 * period, 1.1 * period)
        exact = ms + (times - mt) / local
        steps = np.round(exact)
    return steps, exact, local


def _downbeat(steps: np.ndarray, accents: Optional[Sequence[str]], weights: np.ndarray, spb: int) -> Tuple[int, float]:
    """Which step of the bar the first event falls on, and how bar-like that is."""
    bar = 4 * spb
    best = (-np.inf, 0)
    on_beat = lambda s: s % spb == 0
    for shift in range(bar):
        s = (steps + shift) % bar
        score = 0.25 * np.average(on_beat(s), weights=weights)
        if accents is not None:
            low = np.array([a == "low" for a in accents])
            high = np.array([a == "back" for a in accents])
            if low.any():
                score += 0.5 * np.mean(s[low] == 0) + 0.15 * np.mean(on_beat(s[low]))
            if high.any():
                score += 0.6 * np.mean((s[high] == spb) | (s[high] == 3 * spb))
                score += 0.4 * np.mean(s[high] == 2 * spb)
        if shift == 0:
            score += 0.35  # people nearly always start on the one
        if score > best[0] + 1e-9:
            best = (score, shift)
    return best[1], best[0]


def fit_grid(times, weights=None, bpm: Optional[float] = None, accents: Optional[Sequence[str]] = None,
             triplets: bool = True) -> Grid:
    """Fit a drifting 4/4 grid to event ``times`` (seconds, sorted).

    Args:
        weights: how much each event counts, e.g. its loudness.
        bpm: the tempo, when known; it is still followed for drift.
        accents: per event ``"low"`` (kick), ``"back"`` (snare) or ``""``;
            used to place bar lines. Without it, the first event is beat 1
            unless later events clearly say otherwise.
        triplets: also try a triplet grid.
    """
    times = np.asarray(times, dtype=float)
    if times.size < 3:
        raise ValueError("Need at least 3 events to find a tempo")
    weights = np.ones(times.size) if weights is None else np.asarray(weights, dtype=float)
    tempos = [float(bpm)] if bpm else np.geomspace(*TEMPO_RANGE, 240)
    found = []
    for spb in ((4, 3) if triplets else (4,)):
        for tempo in tempos:
            steps, exact, local = _follow(times, 60.0 / tempo / spb)
            error = exact - steps
            # A grid that puts two events on one line has lost one of them.
            clash = np.mean(np.diff(steps) == 0)
            miss = np.average(error ** 2, weights=weights)
            fit = 1 - np.sqrt(miss) / CHANCE - clash
            # Judge tempos after allowing for normal human looseness, or slow
            # grids would win on sloppy takes.
            judged = 1 - np.sqrt(max(0.0, miss - (HUMAN_S / np.median(local)) ** 2)) / CHANCE - clash
            actual = 60.0 / np.median(local) / spb
            prior = -1.0 * max(0.0, abs(np.log2(actual / 110)) - 0.45) - 0.12 * abs(np.log2(actual / 110))
            shift, bar_score = _downbeat(steps, accents, weights, spb)
            # Triplets must earn it: even 8ths at 120 are also triplets at 80.
            score = judged + prior + 0.25 * bar_score - (0.3 if spb == 3 else 0)
            found.append((score, actual, spb, shift, exact, local, fit))
    found.sort(key=lambda f: -f[0])
    _, tempo, spb, shift, exact, local, fit = found[0]
    others = []
    for f in found[1:]:
        if f[0] > found[0][0] - 0.35 and all(abs(np.log2(f[1] / o)) > 0.08 for o in [tempo] + others):
            others.append(f[1])
    drift = 100 * (local.max() - local.min()) / np.median(local)
    positions = exact - np.round(exact[0]) + shift
    return Grid(float(tempo), spb, positions, float(max(0, fit)), float(drift), [round(o, 1) for o in others[:3]])
