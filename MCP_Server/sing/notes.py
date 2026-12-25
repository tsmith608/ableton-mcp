"""Turns a sung pitch curve into notes, then tunes them.

People slide into notes, wobble on them, sing a little sharp or flat, and
rarely start from a piano's exact pitch. So notes are found first as steady
stretches. The singer's own tuning and key are then worked out together, and
each note moves to the pitch it was most likely meant to be.
"""
import numpy as np
from scipy.ndimage import median_filter

from .pitch import FPS

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLATS = {"DB": "C#", "EB": "D#", "GB": "F#", "AB": "G#", "BB": "A#", "CB": "B", "FB": "E", "E#": "F", "B#": "C"}
SCALES = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10)}
# Krumhansl-Kessler profiles; they only choose between keys that fit equally well.
PROFILES = {"major": (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88),
            "minor": (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)}
CHANGE_COST = 5.0       # how sure to be before calling a pitch move a new note
SHORTEST_S = 0.07
PASSING_S = 0.12        # a shorter stretch with no attack of its own is part of its neighbour
SPREAD = 0.35           # typical singing error, in semitones
DRIFT = 0.15            # how far a singer's tuning wanders between notes, in semitones
OUT_OF_KEY_COST = 2.5   # a clearly sung out-of-key note still survives this


def note_name(midi):
    """Ableton's naming, where MIDI note 60 is C3."""
    return f"{NAMES[midi % 12]}{midi // 12 - 2}"


def parse_key(text):
    """``"F# minor"``, ``"Bbm"`` or ``"C"`` to ``(tonic, mode)``."""
    word = text.strip().replace("♯", "#").replace("♭", "b")
    size = 2 if len(word) > 1 and word[1] in "#b" else 1
    root, rest = word[:size].upper(), word[size:].strip()
    root = FLATS.get(root, root)
    mode = "minor" if rest == "m" or rest.lower() in ("min", "minor") else "major"
    if root not in NAMES or (mode == "major" and rest.lower() not in ("", "maj", "major") and rest != "M"):
        raise ValueError(f"Can't read the key {text!r}; write it like 'F# minor' or 'C major'")
    return NAMES.index(root), mode


def _steps(pitch):
    """Best staircase through a pitch curve; vibrato and slides don't earn a new step."""
    low = int(np.floor(pitch.min())) - 1
    # Half-semitone steps, because the singer's tuning isn't known yet.
    levels = np.arange(low, pitch.max() + 1.5, 0.5)
    miss = np.minimum(np.abs(pitch[:, None] - levels[None]) / 0.6, 2.0) ** 2 / 2
    total, back = miss[0], np.zeros(miss.shape, dtype=int)
    for i in range(1, len(pitch)):
        best = int(np.argmin(total))
        move = total[best] + CHANGE_COST < total
        back[i] = np.where(move, best, np.arange(levels.size))
        total = np.where(move, total[best] + CHANGE_COST, total) + miss[i]
    path = np.empty(len(pitch), dtype=int)
    path[-1] = np.argmin(total)
    for i in range(len(pitch) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return levels[path]


def _dips(level, a, b):
    """Frames inside a held pitch where the voice drops and comes back, as in "da da"."""
    cuts = []
    reach = int(0.12 * FPS)
    for i in range(a + 4, b - 4):
        near = level[max(a, i - 4):min(b, i + 5)]
        if level[i] > near.min():
            continue
        before, after = level[max(a, i - reach):i].max(), level[i + 1:min(b, i + reach + 1)].max()
        if min(before, after) - level[i] > 5 and (not cuts or i - cuts[-1] > SHORTEST_S * FPS):
            cuts.append(i)
    return cuts


def split(midi, level_db):
    """Cut the curve into notes: ``start`` and ``end`` in seconds, ``pitch`` as sung, ``level`` in dB."""
    voiced = ~np.isnan(midi)
    edges = np.flatnonzero(np.diff(np.r_[0, voiced.astype(int), 0]))
    notes = []
    for a, b in zip(edges[::2], edges[1::2]):
        if (b - a) < SHORTEST_S * FPS:
            continue
        curve = median_filter(midi[a:b], 5, mode="nearest")
        stairs = _steps(curve)
        dips = _dips(level_db, a, b)
        cuts = sorted({a, b, *(int(a + 1 + i) for i in np.flatnonzero(np.diff(stairs))), *dips})
        for s, e in zip(cuts, cuts[1:]):
            # The middle of a note is steadier than its slide in and fall off.
            trim = (e - s) // 5
            body = curve[s - a + trim:e - a - trim] if e - s > 5 else curve[s - a:e - a]
            # A voice still travelling through the middle of a stretch isn't holding a note.
            travel = abs(body[-1] - body[0]) if e - s < 0.2 * FPS else 0
            notes.append({"slide": travel > 0.8 or e - s < PASSING_S * FPS,
                          "start": s / FPS, "end": e / FPS, "pitch": float(np.median(body)),
                          "level": float(np.percentile(level_db[s:e], 80)), "attack": s == a or s in dips})
    return _tidy(notes)


def _touch(left, right):
    """The voice carries straight on from one stretch to the next, with no new attack."""
    return bool(left and right) and right["start"] - left["end"] < 0.015 and not right["attack"]


def _tidy(notes):
    """Join slides to the note they belong to, drop specks, and rejoin notes cut by drift."""
    out = []
    for i, n in enumerate(notes):
        following = notes[i + 1] if i + 1 < len(notes) else None
        last = out[-1] if out else None
        into, off = _touch(n, following), _touch(last, n)
        if n["slide"]:
            # Between two notes, a turning point is a real quick note; a step on the way isn't.
            turns = into and off and (n["pitch"] - last["pitch"]) * (following["pitch"] - n["pitch"]) < 0
            if into and not turns:
                following.update(start=n["start"], attack=n["attack"])
                continue
            if off and not into:
                last["end"] = n["end"]
                continue
            if n["end"] - n["start"] < SHORTEST_S:
                continue
        if off and abs(n["pitch"] - last["pitch"]) < 0.7:
            a, b = last["end"] - last["start"], n["end"] - n["start"]
            last["pitch"] = (a * last["pitch"] + b * n["pitch"]) / (a + b)
            last["end"] = n["end"]
            continue
        out.append(n)
    return out


def _fit(pitch, weight, offsets, tonic, mode, strict):
    """Cheapest reading of every sung pitch in one key, letting the tuning drift slowly.

    Returns the cost, the chosen notes, and the tuning at each note.
    """
    sung = pitch[:, None] - offsets
    base = np.round(sung)[..., None] + np.arange(-2, 3)
    outside = ~np.isin((base - tonic) % 12, SCALES[mode])
    cost = np.minimum((sung[..., None] - base) ** 2 / SPREAD ** 2 / 2, 1e3) + outside * (1e6 if strict else OUT_OF_KEY_COST)
    pick = np.argmin(cost, axis=2)[..., None]
    note = np.take_along_axis(base, pick, 2)[..., 0].astype(int)
    cost = np.take_along_axis(cost, pick, 2)[..., 0] * weight[:, None]
    # Singers are more often near concert pitch than a quarter tone away.
    total = cost[0] + (offsets / 0.35) ** 2 / 2
    drift = (offsets[:, None] - offsets) ** 2 / DRIFT ** 2 / 2
    back = np.zeros(cost.shape, dtype=int)
    for i in range(1, pitch.size):
        ways = total[:, None] + drift
        back[i] = np.argmin(ways, axis=0)
        total = ways.min(axis=0) + cost[i]
    path = np.empty(pitch.size, dtype=int)
    path[-1] = np.argmin(total)
    for i in range(pitch.size - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return float(total.min()), note[np.arange(pitch.size), path], offsets[path]


def tune(notes, key=None, in_tune_with_track=False):
    """Give each note a MIDI number (``note``). Returns the key and how sharp the singer was.

    With ``key``, every note lands in that key. Without it the key is worked
    out, and a clearly sung out-of-key note stays. ``in_tune_with_track`` is for
    singing along to music: the singer's tuning is then not allowed for.
    """
    if not notes:
        return {"key": key, "cents_off": 0, "key_given": key is not None}
    pitch = np.array([n["pitch"] for n in notes])
    # Long notes say more about the key, but one long note shouldn't decide it.
    weight = np.sqrt(np.clip([n["end"] - n["start"] for n in notes], 0.05, 1.0))
    offsets = np.zeros(1) if in_tune_with_track else np.round(np.arange(-1, 1.01, 0.1), 1)
    keys = [parse_key(key)] if key else [(t, m) for t in range(12) for m in SCALES]
    best = None
    for tonic, mode in keys:
        cost, chosen, tuning = _fit(pitch, weight, offsets, tonic, mode, key is not None)
        heard = np.bincount(chosen % 12, weights=weight, minlength=12)
        likeness = np.corrcoef(heard, np.roll(PROFILES[mode], tonic))[0, 1] if np.ptp(heard) else 0
        cost -= 1.5 * likeness
        if best is None or cost < best[0]:
            best = cost, tonic, mode, chosen, tuning
    _, tonic, mode, chosen, tuning = best
    for n, c, t in zip(notes, chosen, tuning):
        n["note"] = int(c)
        n["residual"] = float(n["pitch"] - t - c)
    return {"key": f"{NAMES[tonic]} {mode}", "cents_off": round(100 * float(np.median(tuning))),
            "key_given": key is not None}
