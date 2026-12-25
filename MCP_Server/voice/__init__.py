"""voice: turn recordings of a person's mouth into MIDI.

Shared pieces::

    load_recording(path) -> (mono float64 samples, sample_rate)   # video files too
    fit_grid(times, weights=None, bpm=None, accents=None) -> Grid  # follows drift
    write_midi(path, notes, bpm, drums=False)                      # beats in, .mid out

Beatboxing::

    transcribe(path, bpm=None, teach=None) -> dict

Notes are dicts with ``pitch``, ``start_time``, ``duration`` and ``velocity``,
in beats: the shape the ``add_notes_to_clip`` tool takes.
"""

from .midi_file import write_midi
from .recording import load_recording
from .timing import Grid, fit_grid
from .beatbox import transcribe

__all__ = ["load_recording", "fit_grid", "Grid", "write_midi", "transcribe"]
