"""Chooses sound words from measurements, using vocabulary.json."""
import json
import operator
from pathlib import Path

VOCABULARY = Path(__file__).with_name("vocabulary.json")
OPS = {">": operator.gt, "<": operator.lt, ">=": operator.ge, "<=": operator.le}
UNITS = {"lufs": "LUFS", "peak_dbtp": "dB", "centroid_hz": "Hz", "tilt": "dB/oct", "hits_per_s": "per second",
         "filled": "", "noisiness": "", "correlation": ""}
LABELS = {"lufs": "loudness", "peak_dbtp": "true peak", "crest_db": "peak over average", "tilt": "tilt",
          "low_end": "below 250 Hz", "low_mid": "250-500 Hz", "low_mid_bump": "250-500 Hz above neighbours",
          "presence": "2-5 kHz", "presence_bump": "2-5 kHz above neighbours", "sub": "below 60 Hz",
          "air": "above 10 kHz", "width_db": "sides vs middle", "low_width_db": "low-end sides vs middle",
          "correlation": "left/right match", "punch_db": "hit jump", "pump_db": "swell", "hits_per_s": "hits",
          "filled": "time filled", "noisiness": "noise share"}


def vocabulary():
    return json.loads(VOCABULARY.read_text(encoding="utf-8"))["words"]


def show(name, value):
    unit = UNITS.get(name, "dB")
    digits = 2 if unit == "" else 1
    return f"{LABELS.get(name, name)} {value:.{digits}f}{' ' + unit if unit else ''}"


def describe_words(metrics, use="mix"):
    """[(word, evidence, entry)] for every word whose rules all hold."""
    out = []
    for entry in vocabulary():
        if use not in entry["for"]:
            continue
        values = [(name, metrics.get(name)) for name, _, _ in entry["when"]]
        if any(v is None for _, v in values):
            continue
        if all(OPS[op](metrics[name], limit) for name, op, limit in entry["when"]):
            shown = dict.fromkeys(name for name, _ in values)
            out.append((entry["word"], ", ".join(show(n, metrics[n]) for n in shown), entry))
    return out
