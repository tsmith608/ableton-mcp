"""Follows the pitch of one voice, 100 times a second.

YIN's normalised difference function gives several possible pitches for each
frame, and a Viterbi pass picks the smoothest path through them. That avoids the
octave jumps a frame-by-frame choice makes.
"""
import numpy as np
from scipy import signal

RATE = 16000
HOP = 160
FPS = RATE / HOP
LOW_HZ, HIGH_HZ = 65.0, 1500.0
CANDIDATES = 6
UNVOICED_COST = 0.35     # a frame less periodic than this counts as unvoiced
SWITCH_COST = 0.25       # starting or stopping the voice
JUMP_COST = 1.2          # per octave moved between neighbouring frames
OCTAVE_COST = 0.05       # per octave down: a rough voice also half-repeats an octave too low


def _difference(frames, half, max_lag):
    """YIN's cumulative mean normalised difference, one row per frame."""
    size = 2 ** int(np.ceil(np.log2(frames.shape[1] + half)))
    head = np.fft.rfft(frames[:, :half], size)
    cross = np.fft.irfft(np.fft.rfft(frames, size) * np.conj(head), size)[:, :max_lag + 1]
    power = np.cumsum(np.pad(frames ** 2, ((0, 0), (1, 0))), axis=1)
    lags = np.arange(max_lag + 1)
    diff = power[:, [half]] + power[:, lags + half] - power[:, lags] - 2 * cross
    diff = np.maximum(diff, 0)
    mean = np.cumsum(diff[:, 1:], axis=1) / lags[1:]
    out = np.ones_like(diff)
    out[:, 1:] = diff[:, 1:] / np.maximum(mean, 1e-12)
    return out


def track(mono, sr):
    """Return ``(midi, level_db)`` per frame; ``midi`` is a float, NaN where nothing is sung."""
    x = np.asarray(mono, dtype=np.float64)
    if sr != RATE:
        g = np.gcd(int(sr), RATE)
        x = signal.resample_poly(x, RATE // g, int(sr) // g)
    # Rumble and handling noise sit below any sung note.
    x = signal.sosfiltfilt(signal.butter(3, 60, "high", fs=RATE, output="sos"), x)
    half, max_lag = 512, int(RATE / LOW_HZ) + 2
    length = half + max_lag + 1
    n = max(1, x.size // HOP)
    padded = np.pad(x, (length // 2, length))
    frames = np.lib.stride_tricks.sliding_window_view(padded, length)[::HOP][:n]
    level = np.sqrt(np.mean(frames ** 2, axis=1))
    level_db = 20 * np.log10(np.maximum(level, 1e-7))
    loud = np.percentile(level_db, 95)

    midi = np.full((n, CANDIDATES), np.nan)
    cost = np.full((n, CANDIDATES), np.inf)
    min_lag = int(RATE / HIGH_HZ)
    for start in range(0, n, 2000):
        d = _difference(frames[start:start + 2000], half, max_lag)
        for i, row in enumerate(d, start):
            if level_db[i] < loud - 40:
                continue
            dips = np.flatnonzero((row[1:-1] < row[:-2]) & (row[1:-1] <= row[2:])) + 1
            dips = dips[(dips >= min_lag) & (row[dips] < 0.8)]
            if not dips.size:
                continue
            a, b, c = row[dips - 1], row[dips], row[dips + 1]
            curve = np.maximum(a - 2 * b + c, 1e-12)
            lag = dips + np.clip(0.5 * (a - c) / curve, -0.5, 0.5)
            hz = RATE / lag
            depth = np.maximum(b - 0.125 * (a - c) ** 2 / curve, 0)
            price = depth + OCTAVE_COST * np.log2(hz[np.argmin(depth)] / hz)
            keep = np.argsort(price)[:CANDIDATES]
            midi[i, :keep.size] = 69 + 12 * np.log2(hz[keep] / 440)
            cost[i, :keep.size] = price[keep]

    # Last state is "unvoiced".
    states = CANDIDATES + 1
    total = np.r_[cost[0], UNVOICED_COST]
    back = np.zeros((n, states), dtype=int)
    for i in range(1, n):
        step = np.full((states, states), SWITCH_COST)
        step[:-1, :-1] = np.nan_to_num(JUMP_COST * np.abs(midi[i - 1][:, None] - midi[i][None]) / 12, nan=1e6)
        step[-1, -1] = 0
        ways = total[:, None] + step
        back[i] = np.argmin(ways, axis=0)
        total = ways[back[i], np.arange(states)] + np.r_[cost[i], UNVOICED_COST]
    path = np.empty(n, dtype=int)
    path[-1] = np.argmin(total)
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    out = np.full(n, np.nan)
    voiced = path < CANDIDATES
    out[voiced] = midi[np.flatnonzero(voiced), path[voiced]]
    return out, level_db
