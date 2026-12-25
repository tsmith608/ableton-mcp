"""Small synthesizer: music whose tempo, sections, drums and notes are known."""
import numpy as np
from scipy import signal

SR = 44100
rng = np.random.default_rng(1)


def hz(midi):
    return 440 * 2 ** ((midi - 69) / 12)


def kick():
    t = np.arange(int(0.35 * SR)) / SR
    pitch = 48 + 110 * np.exp(-t * 35)
    return np.sin(2 * np.pi * np.cumsum(pitch) / SR) * np.exp(-t * 11) + 0.25 * rng.normal(size=t.size) * np.exp(-t * 400)


def noise(n, lo, hi):
    return signal.sosfilt(signal.butter(2, [lo, hi], "band", fs=SR, output="sos"), rng.normal(size=n))


def snare():
    t = np.arange(int(0.22 * SR)) / SR
    return noise(t.size, 900, 9000) * np.exp(-t * 22) * 0.8 + 0.5 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 28)


def hat():
    t = np.arange(int(0.06 * SR)) / SR
    return noise(t.size, 8000, 16000) * np.exp(-t * 70) * 0.7


def saw(midi, seconds, cutoff):
    t = np.arange(int(seconds * SR)) / SR
    x = signal.sawtooth(2 * np.pi * hz(midi) * t + rng.uniform(0, 6))
    x = signal.sosfilt(signal.butter(2, cutoff, fs=SR, output="sos"), x)
    return x * np.minimum(1, t / 0.01) * np.minimum(1, (seconds - t) / 0.02)


def add(target, sound, at_s, gain):
    start = int(at_s * SR)
    end = min(target.shape[-1], start + sound.shape[-1])
    target[..., start:end] += gain * sound[..., :end - start]


def track(bpm, chords, lead, bass_steps, plan, lead_in=0, pump_db=0, beats=4):
    """plan: (bars, parts) where parts holds k(ick) s(nare) h(at) b(ass) p(ad) l(ead)."""
    beat = 60 / bpm
    bar = beats * beat
    n = int((sum(bars for bars, _ in plan) * bar + lead_in + 0.5) * SR)
    drums, music, done = np.zeros((2, n)), np.zeros((2, n)), 0
    for bars, parts in plan:
        for i in range(bars):
            at = lead_in + (done + i) * bar
            root, minor = chords[i % len(chords)]
            for step in range(4 * beats):
                t = at + step * beat / 4
                if "k" in parts and step % 4 == 0:
                    add(drums, kick(), t, 0.8)
                if "s" in parts and step in (4, 12):
                    add(drums, snare(), t, 0.45)
                if "h" in parts and step % 4 == 2:
                    add(drums, hat(), t, 0.5)
            if "b" in parts:
                for step in bass_steps:
                    add(music, saw(root - 12 if root >= 48 else root, beat * 0.45, 500), at + step * beat / 4, 0.3)
            if "p" in parts:
                for interval in (0, 3 if minor else 4, 7):
                    for side in (0, 1):
                        add(music[side], saw(root + 12 + interval, bar, 2000), at, 0.07)
            if "l" in parts:
                for step, midi in lead:
                    add(music, saw(midi, beat * 0.45, 6000), at + step * beat / 4, 0.13)
        done += bars
    if pump_db:
        phase = ((np.arange(n) / SR - lead_in) % beat) / beat
        music *= 10 ** (-pump_db * np.maximum(0, 1 - phase / 0.8) / 20)
    x = (drums + music).T
    return x / np.abs(x).max() * 0.9
