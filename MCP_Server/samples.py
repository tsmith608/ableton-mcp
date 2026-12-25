"""Read-only search of sample folders on this computer, such as Splice downloads."""
import os
import re
from pathlib import Path
from xml.etree import ElementTree

from .remote_script_install import _live_preference_dirs, _user_library_from_library_cfg

AUDIO_TYPES = {".wav", ".aif", ".aiff", ".flac", ".mp3", ".ogg", ".m4a"}
MAX_FILES = 200000
DRIVE_FOLDER = Path(Path.home().anchor) / "Samples"  # C:\\Samples on Windows
_BPM = re.compile(r"(?<![a-z0-9])(\d{2,3})[\s_-]?bpm(?![a-z])", re.I)
_BARE_BPM = re.compile(r"[_\s-](\d{2,3})(?=[_\s.-]|$)")
_KEY = re.compile(r"(?<![A-Za-z0-9])([A-G])([#b]?)(?:[_\s-]?(maj(?:or)?|min(?:or)?|m))?(?![A-Za-z0-9#])")
_FLATS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#", "Cb": "B", "Fb": "E"}


def ableton_folders():
    """The User Library and sidebar folders from the newest Live's settings."""
    configs = []
    for live in _live_preference_dirs():
        for config in (live / "Library.cfg", live / "Preferences" / "Library.cfg"):
            if config.is_file():
                configs.append(config)
    if not configs:
        return []
    newest = max(configs, key=lambda c: c.stat().st_mtime)
    folders = []
    library = _user_library_from_library_cfg(newest)
    if library is not None:
        folders.append(library)
    try:
        root = ElementTree.parse(newest).getroot()
    except (ElementTree.ParseError, OSError):
        return folders
    for entry in root.iter("UserFolderInfo"):
        for element in entry.iter():
            # Live 12 writes Path as an attribute; other versions may nest it.
            for value in (element.get("Path") or "", element.get("Value") or ""):
                if os.path.isabs(value) and os.path.isdir(value):
                    folders.append(Path(value))
    return folders


def sample_folders():
    """ABLETON_MCP_SAMPLE_DIRS if set, otherwise Splice, C:\\Samples and Ableton's own folders."""
    configured = os.environ.get("ABLETON_MCP_SAMPLE_DIRS", "")
    if configured.strip():
        folders = [Path(p.strip()).expanduser() for p in configured.split(os.pathsep) if p.strip()]
    else:
        home = Path.home()
        folders = [home / "Splice", home / "Documents" / "Splice",
                   home / "OneDrive" / "Documents" / "Splice", home / "Music" / "Splice",
                   DRIVE_FOLDER] + ableton_folders()
    kept = []
    # Shortest first, so a folder inside another one is not searched twice.
    for folder in sorted({f.resolve() for f in folders if f.is_dir()}, key=lambda f: len(f.parts)):
        if not any(folder == other or other in folder.parents for other in kept):
            kept.append(folder)
    return kept


def normalize_key(text):
    match = _KEY.fullmatch(text.strip()[:1].upper() + text.strip()[1:])
    if not match:
        raise ValueError("key must look like C, F#, Am or Bb minor")
    note = match.group(1) + match.group(2)
    quality = (match.group(3) or "").lower()
    return _FLATS.get(note, note) + ("m" if quality.startswith("m") and not quality.startswith("maj") else "")


def describe(path):
    """Tempo and key as written in the file name; None when it does not say."""
    stem = path.stem
    tempo = _BPM.search(stem) or next(
        (m for m in _BARE_BPM.finditer(stem) if 60 <= int(m.group(1)) <= 200), None)
    # Keys come late in Splice names, and "A" can also be an ordinary word.
    keys = [m for m in _KEY.finditer(stem.replace("_", " ")) if m.start() > 0]
    return (int(tempo.group(1)) if tempo else None,
            normalize_key(keys[-1].group(0)) if keys else None)


def search(query="", bpm=None, bpm_tolerance=5, key=None, kind="any", limit=25):
    if kind not in ("any", "loop", "one_shot"):
        raise ValueError("kind must be any, loop or one_shot")
    if not 1 <= limit <= 100:
        raise ValueError("limit must be 1..100")
    folders = sample_folders()
    if not folders:
        raise ValueError("No sample folder found. Set ABLETON_MCP_SAMPLE_DIRS to the folders that hold your samples.")
    wanted_key = normalize_key(key) if key else None
    words = query.lower().split()
    found, seen, total, truncated = [], 0, 0, False
    for root in folders:
        for folder, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for name in sorted(files):
                path = Path(folder) / name
                if name.startswith(".") or path.suffix.lower() not in AUDIO_TYPES:
                    continue
                seen += 1
                if seen > MAX_FILES:
                    truncated = True
                    break
                where = str(path.relative_to(root)).lower()
                if any(word not in where for word in words):
                    continue
                tempo, sample_key = describe(path)
                loop = "loop" in where or (tempo is not None and "one" not in where)
                if kind == "loop" and not loop or kind == "one_shot" and loop:
                    continue
                if bpm is not None and (tempo is None or abs(tempo - bpm) > bpm_tolerance):
                    continue
                if wanted_key and sample_key != wanted_key:
                    continue
                total += 1
                if len(found) < limit:
                    found.append({"name": name, "path": str(path), "folder": str(path.parent.relative_to(root)),
                                  "bpm": tempo, "key": sample_key, "looks_like": "loop" if loop else "one_shot"})
            if truncated:
                break
        if truncated:
            break
    return {"folders_searched": [str(f) for f in folders], "files_seen": min(seen, MAX_FILES),
            "matches": total, "truncated": truncated, "samples": found}
