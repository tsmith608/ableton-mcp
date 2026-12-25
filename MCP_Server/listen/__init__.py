"""listen: turns an audio file into a written description ("sound sheet").

``ears`` measures short clips. This package adds what is needed to follow a
whole piece of music: bars, sections, drum patterns, notes, single-sound
character, and words tied to measurements in ``vocabulary.json``.

    hear(path, bpm=None, first_downbeat_s=None) -> dict   (cached)
    sheet(heard) -> str
    compare(path_a, path_b) -> str

Needs numpy, scipy, soundfile. Notes also need onnxruntime, pictures matplotlib.
"""
from .hear import hear
from .sheet import compare, sheet

__all__ = ["hear", "sheet", "compare"]
