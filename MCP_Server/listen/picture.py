"""Draws the file as a picture: pitch and noise over time, with sections marked."""
import io

import numpy as np

from .hear import load


def picture(h, start_s=None, end_s=None):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    x, sr = load(h["path"])
    a, b = start_s or 0.0, min(end_s or h["seconds"], h["seconds"])
    if not 0 <= a < b:
        raise ValueError("end_s must be after start_s")
    mono = x[int(a * sr):int(b * sr)].mean(axis=1)
    size, columns = 8192, 1100
    mono = np.pad(mono, size // 2)
    starts = np.linspace(0, mono.size - size, min(columns, max(2, mono.size - size))).astype(int)
    window = np.hanning(size)
    freqs = np.fft.rfftfreq(size, 1 / sr)
    edges = np.geomspace(30, min(18000, sr / 2), 241)
    rows = np.clip(np.searchsorted(freqs, edges), 1, freqs.size - 1)
    image = np.empty((240, starts.size), np.float32)
    for c in range(0, starts.size, 64):
        part = np.stack([mono[s:s + size] for s in starts[c:c + 64]]) * window
        mag = np.abs(np.fft.rfft(part, axis=1))
        for r in range(240):
            image[r, c:c + 64] = mag[:, rows[r]:max(rows[r] + 1, rows[r + 1])].max(axis=1)
    image = 20 * np.log10(image + 1e-9) + 3 * np.log2(np.sqrt(edges[:-1] * edges[1:]) / 1000)[:, None]
    top = image.max()

    fig = Figure(figsize=(12, 6), dpi=100, layout="constrained")
    FigureCanvasAgg(fig)
    ax, low = fig.subplots(2, 1, height_ratios=[5, 1], sharex=True)
    ax.pcolormesh(np.linspace(a, b, starts.size + 1), edges, image, vmin=top - 65, vmax=top, cmap="magma", rasterized=True)
    ax.set_yscale("log")
    ax.set_yticks([50, 100, 200, 500, 1000, 2000, 5000, 10000], ["50", "100", "200", "500", "1k", "2k", "5k", "10k"])
    ax.minorticks_off()
    ax.set_ylabel("Frequency (Hz)")
    n = max(1, int((b - a) * sr) // 1000)
    body = np.abs(mono[size // 2:-size // 2])
    body = body[:body.size // n * n].reshape(-1, n)
    low.fill_between(np.linspace(a, b, body.shape[0]), body.max(axis=1), color="#4c78a8", linewidth=0)
    low.set_ylabel("Level")
    low.set_xlabel("Time (s)")
    for s in h.get("sections", []):
        t = h["bars"][s["start"]]
        if a <= t < b:
            for axis in (ax, low):
                axis.axvline(t, color="white" if axis is ax else "black", linewidth=1)
            ax.text(t, edges[-1], f" {s['label']} bar {s['start'] + 1}", color="white", va="top", fontsize=9)
    ax.set_title(h["file"])
    out = io.BytesIO()
    fig.savefig(out, format="png")
    return out.getvalue()
