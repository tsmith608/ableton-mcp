"""Writes what was heard as text that a person or a language model can read."""
import numpy as np

from ..ears.tonal import NOTE_NAMES
from .events import in_bars, pattern, typical_bars
from .hear import hear
from .sections import differences, pattern_length
from .words import describe_words

CANT = ("Can't tell from this: whether it sounds good, what the lyrics say, or for certain which instrument or "
        "plugin made a sound. Overlapping parts hide each other, so export tracks separately for better notes.")


WHOLE_FILE_WORDS = {"quiet", "loud", "pumping"}  # not judged section by section


def clock(seconds):
    seconds = max(0, seconds)
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def _key(keys):
    if not keys:
        return "no clear key"
    name = lambda k: f"{k['key']} {k['mode']}"
    if keys[0]["score"] < 0.55:
        return f"no clear key (closest {name(keys[0])})"
    a, b = keys[:2]
    gap = a["score"] - b["score"]
    if a["mode"] != b["mode"] and gap < 0.12:
        major, minor = (a, b) if a["mode"] == "major" else (b, a)
        if (NOTE_NAMES.index(major["key"]) - NOTE_NAMES.index(minor["key"])) % 12 == 3:
            return f"{name(a)} or {name(b)}: they share the same notes, so the chord that feels like home decides (leaning {name(a)})"
    sure = "likely" if gap > 0.08 else "unsure, almost tied"
    return f"{name(keys[0])} ({sure}; next {name(keys[1])})"


def _words(metrics, use="mix"):
    return [f"  {word}: {entry['means']} ({why})" for word, why, entry in describe_words(metrics, use)] or \
        ["  nothing stands out: every measurement is in the ordinary range"]


def _level_lines(m):
    lines = [f"LEVEL  {m['lufs']:.1f} LUFS, true peak {m['peak_dbtp']:.1f} dB, peaks {m['crest_db']:.1f} dB over average"]
    names = [("sub", "sub <60"), ("bass", "bass 60-250"), ("low_mid", "low-mid 250-500"), ("mid", "mid 500-2k"),
             ("presence", "presence 2-5k"), ("brilliance", "bright 5-10k"), ("air", "air >10k")]
    lines.append("BALANCE (dB of total)  " + " | ".join(f"{label} {m[k]:.0f}" for k, label in names))
    if "width_db" in m:
        lines.append(f"STEREO  sides {m['width_db']:.0f} dB vs middle, left/right match {m['correlation'] or 0:.2f}")
    else:
        lines.append("STEREO  mono file")
    return lines


def _chords(chords):
    names = [name if name and sure >= 0.7 else "?" for name, sure in chords]
    if names.count("?") > len(names) / 3:
        return "unclear"
    size = pattern_length(names)
    if size:
        return " | ".join(names[:size]) + (f"  (repeats every {size} bar{'s' if size > 1 else ''})")
    return " | ".join(names[:16]) + (" ..." if len(names) > 16 else "")


def _line(bar_notes):
    """A part as step:note/length, reduced to its repeating phrase when it has one."""
    show = lambda bar: " ".join(f"{k + 1}:{name}/{size}" for k, name, size in bar) or "-"
    if sum(bool(bar) for bar in bar_notes) < max(1, len(bar_notes) / 3):
        return None
    found = typical_bars(bar_notes)
    if found:
        phrase, share = found
        size = f"{len(phrase)}-bar phrase" if len(phrase) > 1 else "same every bar"
        return " | ".join(map(show, phrase)) + f"  ({size}, {share:.0%} of detected notes fit it)"
    if len(bar_notes) > 4:
        return "plays, but no phrase repeats clearly; ask for the notes of a few bars"
    return " | ".join(map(show, bar_notes))


def sheet(h):
    m, minutes = h["metrics"], clock(h["seconds"])
    lines = [f"SOUND SHEET  {h['file']}", f"KIND  {h['kind']}, {minutes}, {h['sr']} Hz"]
    if h["kind"] == "one sound":
        s = h["sound"]
        lines.append(f"GUESS  {s['guess']}")
        fade = lambda v: f"{v} ms" if v is not None else "not before the file ends"
        lines.append(f"SHAPE  reaches full level in {s['attack_ms']} ms, falls 20 dB by {fade(s['decay_20db_ms'])}, 40 dB by {fade(s['decay_40db_ms'])}")
        if "note" in s:
            fall = f", starts {s['falls_semitones']:.0f} semitones higher and falls" if "falls_semitones" in s else ""
            lines.append(f"PITCH  {s['note']} {s['cents']:+d} cents ({s['pitch_hz']} Hz){fall}")
        else:
            lines.append("PITCH  none clear")
        lines += _level_lines(m) + ["CHARACTER"] + _words(m, "sound") + [CANT]
        return "\n".join(lines)

    g = h["grid"]
    if g is None:
        lines += ["TEMPO  no beat found", f"KEY  {_key(h['keys'])}"] + _level_lines(m) + ["CHARACTER"] + _words(m) + [CANT]
        return "\n".join(lines)
    how = "strong fit" if g["steady"] and g["fit"] >= 0.45 else "fair fit" if g["steady"] else "POOR FIT"
    lines.append(f"TEMPO  {g['bpm']:g} BPM ({g['tempo_source']}; {how}). Half or double time is possible.")
    if not g["steady"]:
        lines.append("  WARNING: the beat is not steady or not found, so bars, drum patterns and sections below are unreliable.")
    if g["triplets"]:
        lines.append("  Swung or triplet feel: hits sit on thirds of a beat, so the 16-step patterns below are only approximate.")
    lines.append(f"BAR 1  at {clock(g['offset_s'])} ({g['downbeat_source']}). {g['beats_per_bar']:g} beats per bar{' (assumed)' if g['tempo_source'] != 'you gave it' else ''}.")
    lines.append(f"KEY  {_key(h['keys'])}")
    if h["named_bpm"] or h["named_key"]:
        lines.append(f"FILE NAME SAYS  {' '.join(str(v) for v in (h['named_bpm'] and str(h['named_bpm']) + ' BPM', h['named_key']) if v)}")
    lines += _level_lines(m) + ["CHARACTER"] + _words(m)
    overall = {w for w, _, _ in describe_words(m)} - WHOLE_FILE_WORDS

    bars, before, steps = h["bars"], None, int(4 * g["beats_per_bar"])
    bass = in_bars(h["bass"], bars, steps) if h.get("bass") is not None else None
    top = in_bars(h["top"], bars, steps) if h.get("top") is not None else None
    lines += ["", f"SECTIONS  {' '.join(s['label'] + str(s['end'] - s['start']) for s in h['sections'])}  (letter = sounds alike, number = bars)",
              f"  Drums: {int(4 * g['beats_per_bar'])} steps per bar, x = nearly every bar, o = some bars. kick, snare and hat mean low, mid and high hits, so a piano or guitar can show up there too. Notes: step:note/length in 16ths, C3 = middle C."]
    for s in h["sections"]:
        a, b = s["start"], s["end"]
        role = f", maybe {s['role']}" if s.get("role") else ""
        lines.append(f"[{s['label']}] bars {a + 1}-{b}  {clock(bars[a])}-{clock(min(bars[b], h['seconds']))}{role}")
        if before:
            lines.append("  change: " + (", ".join(differences(before["avg"], s["avg"])) or "subtle"))
        if s["brightness_trend_oct"] > 0.5:
            lines.append(f"  gets steadily brighter ({s['brightness_trend_oct']:.1f} octaves), like a filter opening or a riser")
        elif s["brightness_trend_oct"] < -0.5:
            lines.append(f"  gets steadily darker ({-s['brightness_trend_oct']:.1f} octaves), like a filter closing")
        if abs(s["level_trend_db"]) > 3:
            lines.append(f"  {'swells' if s['level_trend_db'] > 0 else 'fades'} by {abs(s['level_trend_db']):.0f} dB")
        if s["metrics"]:
            words = {w for w, _, _ in describe_words(s["metrics"])} - WHOLE_FILE_WORDS
            extra, missing = sorted(words - overall), sorted(overall - words)
            text = "; ".join(t for t in ("also " + ", ".join(extra) if extra else "", "not " + ", ".join(missing) if missing else "") if t)
            lines.append(f"  {s['metrics']['lufs']:.0f} LUFS" + (f"; compared with the whole: {text}" if text else ""))
        for name in ("kick", "snare", "hat"):
            text = pattern(h["drums"][name][a:b])
            if set(text) - {".", " "}:
                lines.append(f"  {name:5} {text}")
        harmony = top is None or sum(bool(bar) for bar in top[a:b]) >= (b - a) / 2
        lines.append(f"  chords {_chords(h['chords'][a:b]) if harmony else 'none heard'}")
        for name, part in (("bass", bass), ("top", top)):
            text = _line(part[a:b]) if part else None
            if text:
                lines.append(f"  {name:5} {text}")
        before = s
    if h["gaps"]:
        lines.append("SILENCES  " + ", ".join(f"{clock(a)}-{clock(b)}" for a, b in h["gaps"][:12]))
    if h["notes"] is None:
        lines.append("Notes were skipped because onnxruntime is not installed.")
    lines += ["", CANT]
    return "\n".join(lines)


def compare(path_a, path_b):
    """What changes going from A to B. Tone is compared with loudness taken out."""
    a, b = hear(path_a), hear(path_b)
    ma, mb = a["metrics"], b["metrics"]
    lines = [f"A = {a['file']}", f"B = {b['file']}", "Going from A to B (tone ignores the loudness difference):"]
    rules = [("lufs", 1, "louder", "quieter", "LUFS"), ("sub", 2, "more sub (<60 Hz)", "less sub (<60 Hz)", "dB"),
             ("bass", 2, "more bass (60-250 Hz)", "less bass (60-250 Hz)", "dB"),
             ("low_mid", 2, "more low-mids (250-500 Hz)", "less low-mids (250-500 Hz)", "dB"),
             ("mid", 2, "more mids (500 Hz-2 kHz)", "less mids (500 Hz-2 kHz)", "dB"),
             ("presence", 2, "more presence (2-5 kHz)", "less presence (2-5 kHz)", "dB"),
             ("brilliance", 2, "more brightness (5-10 kHz)", "less brightness (5-10 kHz)", "dB"),
             ("air", 3, "more air (>10 kHz)", "less air (>10 kHz)", "dB"),
             ("width_db", 2, "wider", "narrower", "dB"), ("crest_db", 1.5, "more dynamic", "more squashed", "dB"),
             ("punch_db", 2, "punchier", "softer hits", "dB"), ("pump_db", 2, "pumps more", "pumps less", "dB"),
             ("hits_per_s", 1.5, "busier", "sparser", "hits/s")]
    for name, least, up, down, unit in rules:
        x, y = ma.get(name), mb.get(name)
        if x is not None and y is not None and abs(y - x) >= least:
            lines.append(f"  {up if y > x else down}: {abs(y - x):.1f} {unit} ({x:.1f} to {y:.1f})")
    if len(lines) == 3:
        lines.append("  no difference big enough to matter")
    words = lambda h: {w for w, _, _ in describe_words(h["metrics"], "sound" if h["kind"] == "one sound" else "mix")}
    wa, wb = words(a), words(b)
    lines.append(f"Only A is: {', '.join(sorted(wa - wb)) or '-'}. Only B is: {', '.join(sorted(wb - wa)) or '-'}. Both: {', '.join(sorted(wa & wb)) or '-'}.")
    for h, tag in ((a, "A"), (b, "B")):
        tempo = f"{h['grid']['bpm']:g} BPM, " if h["grid"] else ""
        lines.append(f"{tag}: {tempo}{_key(h['keys'])}" + (f", {h['sound']['note']}" if h.get("sound", {}).get("note") else ""))
    return "\n".join(lines)


def note_list(h, start_bar=1, end_bar=4, part="all"):
    """Notes in beats from start_bar, in the shape Ableton's MIDI clip tools take."""
    if part not in ("all", "bass", "top"):
        raise ValueError("part must be all, bass or top")
    if not h.get("grid") or h.get("notes") is None:
        raise ValueError("No beat or no notes were found in this file")
    beat, zero = h["grid"]["beat_s"], h["bars"][0] + (start_bar - 1) * h["grid"]["beats_per_bar"] * h["grid"]["beat_s"]
    end = (end_bar - start_bar + 1) * h["grid"]["beats_per_bar"]
    if end <= 0:
        raise ValueError("end_bar must not be before start_bar")
    chosen = h["notes"] if part == "all" else h[part]
    out = []
    for s, e, midi, strength in chosen:
        at = (s - zero) / beat
        if -0.05 <= at < end - 0.05:
            out.append({"pitch": midi, "start_time": round(float(max(0, at)), 3), "duration": round(float((e - s) / beat), 3),
                        "velocity": int(np.clip(40 + 90 * strength, 1, 127))})
    return out
