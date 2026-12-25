"""Splits a piece into sections where the arrangement changes, on bar lines."""
import numpy as np
from scipy import signal

BANDS = [("sub", 20, 60), ("bass", 60, 250), ("low_mid", 250, 500), ("mid", 500, 2000),
         ("presence", 2000, 5000), ("brilliance", 5000, 10000), ("air", 10000, 20000)]
FLOOR = -70.0


def bar_table(x, sr, bars, drums):
    """One row per bar: level, level in each band, side level, brightness and drum hits."""
    mid = x.mean(axis=1)
    side = (x[:, 0] - x[:, 1]) / 2 if x.shape[1] == 2 else np.zeros(x.shape[0], np.float32)
    rows = []
    size = 4096
    window = np.hanning(size)
    freqs = np.fft.rfftfreq(size, 1 / sr)
    for i, (a, b) in enumerate(zip(bars[:-1], bars[1:])):
        s, e = int(max(0, a) * sr), int(max(0, b) * sr)
        part = mid[s:e]
        if part.size < size:
            part = np.pad(part, (0, size - part.size))
        frames = np.lib.stride_tricks.sliding_window_view(part, size)[::size // 2]
        power = (np.abs(np.fft.rfft(frames * window, axis=1)) ** 2).mean(axis=0) * 4 / window.sum() ** 2 / 2
        db = lambda p: float(max(FLOOR, 10 * np.log10(p + 1e-12)))
        row = {name: db(power[(freqs >= lo) & (freqs < hi)].sum()) for name, lo, hi in BANDS}
        audible = freqs >= 100
        row["level"] = db(float(np.mean(part ** 2)))
        row["side"] = db(float(np.mean(side[s:e] ** 2)) if e > s else 0)
        row["bright_oct"] = float(np.log2(max(60, (freqs * power)[audible].sum() / (power[audible].sum() + 1e-12))))
        for name in ("kick", "snare", "hat"):
            row[name] = float((drums[name][i] > 0.45).sum())
        rows.append(row)
    return rows


def _features(table):
    """Scaled so that a change of about 1 is clearly heard."""
    cols = [np.array([r[name] for r in table]) / 8 for name, _, _ in BANDS]
    cols.append(np.array([r["side"] for r in table]) / 10)
    cols += [np.minimum([r[name] for r in table], 8) / 4 for name in ("kick", "snare", "hat")]
    return np.stack(cols, axis=1)


def find_sections(table, shortest=4, threshold=0.9):
    f = _features(table)
    n = len(f)
    change = np.zeros(n)
    for b in range(1, n):
        width = min(4, b, n - b)
        gap = np.median(f[b:b + width], axis=0) - np.median(f[b - width:b], axis=0)
        # Music usually changes on 4 and 8 bar lines.
        change[b] = np.linalg.norm(gap) * (1.25 if b % 8 == 0 else 1.1 if b % 4 == 0 else 0.8)
    cuts = [0, n]
    for b in np.argsort(-change):
        if change[b] < threshold:
            break
        if all(abs(b - c) >= shortest for c in cuts):
            cuts.append(int(b))
    cuts.sort()
    means = [np.median(f[a:b], axis=0) for a, b in zip(cuts[:-1], cuts[1:])]
    labels, kinds = [], []
    for m in means:
        near = [i for i, k in enumerate(kinds) if np.linalg.norm(m - k) < threshold]
        if near:
            labels.append(near[0])
        else:
            labels.append(len(kinds))
            kinds.append(m)
    out = []
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        rows = table[a:b]
        avg = {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
        trend = lambda k: float(np.polyfit(np.arange(b - a), [r[k] for r in rows], 1)[0] * (b - a - 1)) if b - a >= 4 else 0.0
        out.append({"label": chr(65 + labels[i] % 26), "start": a, "end": b, "avg": avg,
                    "brightness_trend_oct": round(trend("bright_oct"), 2), "level_trend_db": round(trend("level"), 1)})
    _name(out)
    return out


def _name(sections):
    """Guess a role from energy alone. These are guesses about function, not facts."""
    if len(sections) < 3:
        return
    levels = [s["avg"]["level"] for s in sections]
    top = max(levels)
    for i, s in enumerate(sections):
        low = max(s["avg"]["sub"], s["avg"]["bass"])
        full_low = max(max(o["avg"]["sub"], o["avg"]["bass"]) for o in sections)
        full = s["avg"]["level"] > top - 3 and low > full_low - 5
        after = sections[i + 1] if i + 1 < len(sections) else None
        if full:
            s["role"] = "drop or chorus (full energy)"
        elif i == 0:
            s["role"] = "intro"
        elif after is None:
            s["role"] = "outro"
        elif after["avg"]["level"] > top - 3 and (s["brightness_trend_oct"] > 0.4 or s["level_trend_db"] > 2):
            s["role"] = "build"
        elif low < full_low - 10:
            s["role"] = "breakdown"
        else:
            s["role"] = "verse or groove"


def pattern_length(items):
    """Shortest repeat (1, 2, 4 or 8) that explains at least 80% of a list."""
    for size in (1, 2, 4, 8):
        if len(items) >= 2 * size:
            same = np.mean([items[i] == items[i % size] for i in range(size, len(items))])
            if same >= 0.8:
                return size
    return None
