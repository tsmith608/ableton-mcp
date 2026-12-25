"""Finds the beat grid: one steady tempo, where beat 1 falls, and how well it fits.

Assumes 4/4 unless told otherwise, and a tempo that never changes, which suits music made in a DAW.
``fit`` says how much the audio agrees, so a live or drifting performance is
reported as such and not forced onto bars.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..ears._dsp import next_pow2
from ..ears.rhythm import estimate_tempo, spectral_flux

FPS = 200
LOOSE = 0.25  # least share of onset energy that the grid must explain


def novelty(mono, sr):
    hop = int(round(sr / FPS))
    full = spectral_flux(mono, sr, next_pow2(0.02 * sr), hop, 30.0, min(16000.0, sr / 2))
    low = spectral_flux(mono, sr, next_pow2(0.04 * sr), hop, 20.0, 150.0)
    return full, low, sr / hop


def _pulse(nov, fps, bpm, multiple=1):
    """Size and phase of the pulse at ``multiple`` hits per beat (0..1)."""
    t = np.arange(nov.size) / fps
    z = np.sum(nov * np.exp(-2j * np.pi * t * bpm / 60 * multiple))
    return z / max(nov.sum(), 1e-12)


def _score(nov, fps, bpm):
    return sum(abs(_pulse(nov, fps, bpm, m)) for m in (1, 2, 4))


def _refine(nov, fps, bpm):
    """Sharpen a tempo by looking at the whole file at once."""
    seconds = nov.size / fps
    span = 0.02 * bpm
    step = min(0.05, 60 / seconds * 0.05)
    tempos = np.arange(bpm - span, bpm + span, step)
    if tempos.size > 1500:
        tempos = np.linspace(bpm - span, bpm + span, 1500)
    # The slow pulse alone is smooth enough to search coarsely.
    scores = np.array([_score(nov, fps, b) for b in tempos])
    best = float(tempos[int(np.argmax(scores))])
    # DAW projects nearly always use whole or half tempos.
    for grid in (1.0, 0.5):
        snapped = round(best / grid) * grid
        if abs(snapped - best) <= max(0.06, 12 / seconds) and _score(nov, fps, snapped) >= 0.93 * scores.max():
            return float(snapped)
    return round(best, 2)


def _scan(nov, fps):
    """Best tempo by trying them all on the first 40 s; catches syncopation that fools ``estimate_tempo``."""
    part = nov[:int(40 * fps)]
    tempos = np.arange(70, 180.5, 0.5)
    prior = np.exp(-0.5 * np.log2(tempos / 120) ** 2)
    return float(tempos[int(np.argmax([_score(part, fps, b) for b in tempos] * prior))])


def find_grid(mono, sr, bpm=None, first_downbeat_s=None, hint_bpm=None, beats_per_bar=4, harmony=None):
    full, low, fps = novelty(mono, sr)
    seconds = mono.size / sr
    nov = full / max(full.max(), 1e-9) + low / max(low.max(), 1e-9)
    nov = np.maximum(nov - gaussian_filter1d(nov, fps * 0.4), 0)
    if not np.any(nov > 0):
        return None
    source = "you gave it"
    if bpm is None:
        guess = estimate_tempo(full, fps)
        source = "measured"
        candidates = [g for g in (guess, hint_bpm) if g]
        # A loop is normally cut to a whole number of bars.
        if seconds < 40:
            for bars in (1, 2, 4, 8, 16):
                b = bars * 60 * beats_per_bar / seconds
                if 65 <= b <= 185 and abs(b - round(b)) < 0.06:
                    candidates.append(round(b))
        scanned = _scan(nov, fps)
        # Half or double of the first guess is the same pulse, so keep the guess.
        if not guess or all(abs(scanned / guess / k - 1) > 0.03 for k in (0.5, 1, 2)):
            candidates.append(scanned)
        else:
            scanned = None
        refined = [(_score(nov, fps, b) * (1 if c == guess else 1 / 1.25 if c == scanned else 1.25), b)
                   for c, b in ((c, _refine(nov, fps, c)) for c in candidates)]
        if hint_bpm:
            hinted = _refine(nov, fps, hint_bpm)
            if _score(nov, fps, hinted) > 0.5 * max(r[0] for r in refined):
                refined, source = [(1, hinted)], "file name, and the audio agrees"
        bpm = max(refined)[1]
    beat = 60 / bpm

    # Phase: slide the beat grid and keep the position that lands on most onsets.
    t = np.arange(nov.size) / fps
    shifts = np.arange(0, beat, 0.0025)
    smooth = gaussian_filter1d(full / max(full.max(), 1e-9) + 2 * low / max(low.max(), 1e-9), 0.008 * fps)
    n_beats = max(1, int(seconds / beat))
    hits = np.array([np.interp(s + beat * np.arange(n_beats), t, smooth, right=0).mean() for s in shifts])
    offset = float(shifts[int(np.argmax(hits))])
    offset += 0.009  # the analysis window sees a hit slightly before it happens
    if offset > beat - 0.04:
        offset -= beat

    # Fit: onset energy within 30 ms of a 16th line, less what chance gives.
    peaky = np.where(nov > 0.15 * nov.max(), nov, 0)
    def fit_to(step):
        dist = np.abs((t - offset + step / 2) % step - step / 2)
        window = min(0.025, step / 5)
        chance = 2 * window / step
        return float((peaky[dist <= window].sum() / max(peaky.sum(), 1e-9) - chance) / (1 - chance))
    straight, triplet = fit_to(beat / 4), fit_to(beat / 3)
    fit = max(straight, triplet)
    # A drifting performance keeps no common phase between the start and the end.
    drift = None
    if n_beats >= 32:
        phases = [np.angle(_pulse(part, fps, bpm, 1) * np.exp(-2j * np.pi * i * part.size / fps * bpm / 60))
                  for i, part in enumerate(np.array_split(nov[:nov.size // 4 * 4], 4))]
        drift = float(1 - abs(np.mean(np.exp(1j * np.array(phases)))))

    how = "you gave it"
    if first_downbeat_s is not None:
        offset = float(first_downbeat_s) % (beats_per_bar * beat)
    else:
        loud = np.flatnonzero(np.abs(mono) > 0.01 * np.abs(mono).max())
        start = loud[0] / sr if loud.size else 0.0
        if start < 0.08 and offset < 0.08:
            how = "assumed: the file starts on beat 1"
        else:
            how = "estimated from where the music starts and where chords, bass and level change"
            step = lambda b: float(np.interp(offset + b * beat, t, gaussian_filter1d(low, 0.01 * fps), right=0))
            size = int(beats_per_bar * beat * sr)
            cycle = max(1, round(beats_per_bar))
            votes = np.zeros(cycle)
            for b in range(n_beats):
                votes[b % cycle] += step(b) / max(low.max(), 1e-9) / n_beats
                a = int((offset + b * beat) * sr)
                if a - size > 0 and a + size < mono.size:
                    before, after = (np.sqrt(np.mean(mono[i:i + size] ** 2)) + 1e-4 for i in (a - size, a))
                    votes[b % cycle] += abs(np.log2(after / before)) ** 2 * cycle / n_beats
            if harmony is not None and n_beats > cycle:
                chroma, at = harmony
                index = np.floor((at - offset) / beat).astype(int)
                per_beat = np.array([chroma[index == b].sum(axis=0) for b in range(n_beats)])
                per_beat /= np.linalg.norm(per_beat, axis=1, keepdims=True) + 1e-9
                for b in range(1, n_beats):
                    votes[b % cycle] += (1 - per_beat[b] @ per_beat[b - 1]) * 2 * cycle / n_beats
            if start > 0.08:  # music after a silence usually enters on beat 1
                votes[int(round((start - offset) / beat)) % cycle] += 0.5
            offset += int(np.argmax(votes)) * beat
    return {"bpm": float(bpm), "beats_per_bar": beats_per_bar, "beat_s": beat, "offset_s": offset, "fit": round(fit, 2), "triplets": triplet > straight + 0.1,
            "drift": None if drift is None else round(drift, 2), "tempo_source": source, "downbeat_source": how,
            "steady": fit >= LOOSE and (drift is None or drift < 0.35)}


def bar_starts(grid, seconds):
    bar = grid["beats_per_bar"] * grid["beat_s"]
    first = grid["offset_s"] % bar if grid["offset_s"] >= 0 else grid["offset_s"]
    count = max(1, int((seconds - first) / bar + 0.1))
    return first + bar * np.arange(count + 1)
