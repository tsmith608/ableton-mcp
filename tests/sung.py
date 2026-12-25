"""Makes singing-like audio with known notes, for tests."""
import numpy as np
from scipy import signal

VOWELS = {"ah": (700, 1200, 2600), "oo": (320, 800, 2300), "ee": (300, 2200, 3000)}


def sing(notes, sr=44100, vowel="ah", cents_off=0, wobble=0, vibrato=0.3, slide=2.0, noise=0.003, consonants=True, seed=0):
    """``notes`` is a list of (midi, start_s, length_s). ``wobble`` is random error per note, in semitones."""
    rng = np.random.default_rng(seed)
    total = int((max(s + d for _, s, d in notes) + 0.4) * sr)
    pitch, gain, hiss = np.zeros(total), np.zeros(total), np.zeros(total)
    before = None
    for midi, start, length in notes:
        a, n = int(start * sr), int(length * sr)
        t = np.arange(n) / sr
        aim = midi + cents_off / 100 + rng.normal(0, wobble)
        origin = aim - slide if before is None else before
        curve = aim + (origin - aim) * np.exp(-t / 0.025) * (1 if before is None or abs(before - aim) > 0.5 else 0)
        curve += vibrato * np.sin(2 * np.pi * 5.5 * t) * np.clip((t - 0.2) / 0.2, 0, 1)
        pitch[a:a + n] = curve
        shape = np.minimum(1, (np.arange(n) + 1) / (0.03 * sr)) * np.minimum(1, (n - np.arange(n)) / (0.04 * sr))
        gain[a:a + n] = shape if consonants else 1
        if consonants:
            burst = min(n, int(0.015 * sr))
            hiss[a:a + burst] += 0.15 * rng.normal(size=burst)
        before = aim
    phase = np.cumsum(440 * 2 ** ((pitch - 69) / 12)) / sr
    source = signal.sawtooth(2 * np.pi * phase) * gain + hiss
    voice = np.zeros(total)
    for i, f in enumerate(VOWELS[vowel]):
        b, a = signal.iirpeak(f, f / (90 + 40 * i), fs=sr)
        voice += signal.lfilter(b, a, source) / (1 + i)
    voice += 0.05 * source
    return 0.5 * voice / np.abs(voice).max() + noise * rng.normal(size=total)
