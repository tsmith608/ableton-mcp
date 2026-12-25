"""Read the sound out of a recording, including phone videos."""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np

SAMPLE_RATE = 44100
MAX_SECONDS = 600


def load_recording(path, sample_rate: int = SAMPLE_RATE) -> Tuple[np.ndarray, int]:
    """Decode any audio or video file to mono float64 at ``sample_rate``.

    Raises ``ValueError`` when the file is missing, has no sound, or is longer
    than ``MAX_SECONDS``.
    """
    import av  # imported here so the rest of the package works without it

    path = os.fspath(path)
    if not os.path.isfile(path):
        raise ValueError(f"Recording not found: {path}")
    chunks, total = [], 0
    try:
        with av.open(path) as container:
            if not container.streams.audio:
                raise ValueError(f"No sound in {path}")
            resampler = av.AudioResampler(format="flt", layout="mono", rate=sample_rate)

            def keep(frames):
                nonlocal total
                for frame in frames:
                    chunk = frame.to_ndarray().reshape(-1)
                    total += chunk.size
                    if total > MAX_SECONDS * sample_rate:
                        raise ValueError(f"Recording is longer than {MAX_SECONDS // 60} minutes")
                    chunks.append(chunk)

            for frame in container.decode(audio=0):
                keep(resampler.resample(frame))
            keep(resampler.resample(None))
    except av.FFmpegError as exc:
        raise ValueError(f"Could not read {path}: {exc}") from exc
    if not total:
        raise ValueError(f"No sound in {path}")
    return np.concatenate(chunks).astype(np.float64), sample_rate
