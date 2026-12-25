"""The listen package on synthesized music, where the right answers are known."""
import json

import pytest

np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")
pytest.importorskip("scipy")
pytest.importorskip("onnxruntime")

from make_audio import SR, hat, hz, kick, snare, track
from MCP_Server.listen import compare, hear, sheet
from MCP_Server.listen.events import pattern
from MCP_Server.listen.sheet import note_list
from MCP_Server.listen.words import LABELS, OPS, describe_words, vocabulary


AM = [(45, True), (41, False), (48, False), (43, False)]
LEAD = [(0, 76), (3, 72), (6, 69), (10, 72)]


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return tmp_path_factory.mktemp("audio")


def write(folder, name, x):
    sf.write(folder / name, x, SR)
    return str(folder / name)


@pytest.fixture(scope="module")
def song(folder):
    plan = [(8, "ph"), (8, "kshbpl"), (8, "p"), (8, "kshbpl")]
    return hear(write(folder, "song.wav", track(124, AM, LEAD, [2, 6, 10, 14], plan)))


@pytest.fixture(scope="module")
def late(folder):
    x = track(97, AM, LEAD, [0, 3, 6, 10], [(8, "kh"), (8, "kshbp")], lead_in=1.3, pump_db=12)
    return hear(write(folder, "late.wav", x))


def test_tempo_and_sections(song):
    assert song["grid"]["bpm"] == 124
    assert [(s["start"], s["end"]) for s in song["sections"]] == [(0, 8), (8, 16), (16, 24), (24, 32)]
    assert song["sections"][1]["label"] == song["sections"][3]["label"] != song["sections"][2]["label"]


def test_drum_patterns(song):
    full, pad = song["sections"][1], song["sections"][2]
    rows = {k: pattern(v[full["start"]:full["end"]]) for k, v in song["drums"].items()}
    assert rows == {"kick": "x... x... x... x...", "snare": ".... x... .... x...", "hat": "..x. ..x. ..x. ..x."}
    for v in song["drums"].values():
        assert pattern(v[pad["start"]:pad["end"]]) == ".... .... .... ...."


def test_chords_and_key(song):
    assert [name for name, _ in song["chords"][:4]] == ["Am", "F", "C", "G"]
    assert {(k["key"], k["mode"]) for k in song["keys"][:2]} == {("A", "minor"), ("C", "major")}


def test_sheet_reads_the_lead(song):
    text = sheet(song)
    assert "1:E4/2 4:C4/" in text and "KEY  " in text
    assert "kick drops out" in text and "maybe breakdown" in text


def test_first_beat_after_a_gap_and_pumping(late):
    assert late["grid"]["bpm"] == 97
    assert late["grid"]["offset_s"] == pytest.approx(1.3, abs=0.03)
    assert "pumping" in [w for w, _, _ in describe_words(late["metrics"])]


def test_steady_music_does_not_pump(song):
    assert song["metrics"]["pump_db"] < 3


def test_given_grid_is_used(folder):
    x = track(120, AM, [], [], [(8, "kp")], beats=3)
    h = hear(write(folder, "three.wav", x), bpm=120, first_downbeat_s=0, beats_per_bar=3)
    assert len(h["chords"]) == 8 and [c for c, _ in h["chords"][:4]] == ["Am", "F", "C", "G"]
    assert pattern(h["drums"]["kick"]) == "x... x... x..."


def test_notes_for_live(folder):
    h = hear(write(folder, "bass.wav", track(120, [(45, True)], [], [0, 4, 10], [(4, "b")])))
    notes = note_list(h, 2, 2, "bass")
    assert [n["pitch"] for n in notes] == [45, 45, 45]
    assert [n["start_time"] for n in notes] == pytest.approx([0, 1, 2.5], abs=0.08)
    json.dumps(notes)
    with pytest.raises(ValueError):
        note_list(h, 3, 2)


@pytest.mark.parametrize("make, guess", [(kick, "kick"), (snare, "snare or clap"), (hat, "hi-hat or other cymbal")])
def test_single_hits(folder, make, guess):
    x = make()
    h = hear(write(folder, make.__name__ + ".wav", 0.9 * x / np.abs(x).max()))
    assert h["kind"] == "one sound" and h["sound"]["guess"] == guess


def test_808_pitch(folder):
    t = np.arange(2 * SR) / SR
    h = hear(write(folder, "808.wav", 0.8 * np.sin(2 * np.pi * hz(29.2) * t) * np.exp(-1.2 * t)))
    assert h["sound"]["note"] == "F0" and h["sound"]["cents"] == pytest.approx(20, abs=5)


def test_soft_kicks_alone_are_not_snares(folder):
    t = np.arange(SR // 2) / SR
    x = np.tile(0.8 * np.sin(2 * np.pi * 55 * t) * np.exp(-12 * t), 16)
    h = hear(write(folder, "kicks.wav", x), bpm=120, first_downbeat_s=0)
    assert pattern(h["drums"]["snare"]) == pattern(h["drums"]["hat"]) == ".... .... .... ...."


def test_free_time_is_flagged(folder):
    rng = np.random.default_rng(3)
    x = np.zeros(30 * SR)
    for at in np.cumsum(rng.uniform(0.15, 0.9, 50)):
        s = kick()
        if (at + 1) * SR < x.size:
            x[int(at * SR):int(at * SR) + s.size] += s
    assert "unreliable" in sheet(hear(write(folder, "free.wav", 0.5 * x / np.abs(x).max())))


def test_compare_names_the_change(folder):
    from scipy import signal
    x = track(120, AM, LEAD, [0], [(4, "kshpl")])
    a = write(folder, "open.wav", x)
    b = write(folder, "dull.wav", signal.sosfilt(signal.butter(4, 1500, fs=SR, output="sos"), x, axis=0) * 0.5)
    text = compare(a, b)
    assert "quieter" in text and "less brightness" in text and "less air" in text


def test_vocabulary_is_well_formed(song):
    for entry in vocabulary():
        assert set(entry) == {"word", "for", "when", "means", "less", "more", "checked"}
        for name, op, limit in entry["when"]:
            assert name in LABELS and op in OPS and isinstance(limit, (int, float))


def test_picture(song):
    pytest.importorskip("matplotlib")
    from MCP_Server.listen.picture import picture
    assert picture(song)[:8] == b"\x89PNG\r\n\x1a\n"


def test_bad_files(folder):
    with pytest.raises(ValueError, match="not found"):
        hear(str(folder / "missing.wav"))
    (folder / "text.wav").write_text("hello")
    with pytest.raises(ValueError, match="Can't read"):
        hear(str(folder / "text.wav"))
    with pytest.raises(ValueError, match="silent"):
        hear(write(folder, "silent.wav", np.zeros(SR)))
