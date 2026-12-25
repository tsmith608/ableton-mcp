import numpy as np
import pytest

pytest.importorskip("scipy")
sf = pytest.importorskip("soundfile")
pytest.importorskip("av")

from MCP_Server.sing import sing_to_notes, transcribe_melody
from MCP_Server.sing.notes import note_name, parse_key
from tests.sung import sing

SR = 44100
# C major, 120 BPM, in beats
TUNE = [(60, 0, 1), (62, 1, 1), (64, 2, 1), (60, 3, 1), (67, 4, 2), (65, 6, 1), (64, 7, 1), (62, 8, 2), (60, 10, 2)]


def take(tmp_path, notes=TUNE, bpm=120, **how):
    path = tmp_path / "take.wav"
    sf.write(path, sing([(m, 0.5 + s * 60 / bpm, 0.9 * d * 60 / bpm) for m, s, d in notes], SR, **how), SR)
    return path


@pytest.mark.parametrize("how", [{}, {"cents_off": 40}, {"wobble": 0.15}, {"vibrato": 0.7}, {"noise": 0.03}, {"vowel": "ee"}])
def test_finds_the_melody(tmp_path, how):
    r = transcribe_melody(take(tmp_path, **how), bpm=120)
    assert [n["pitch"] for n in r["notes"]] == [m for m, _, _ in TUNE]
    assert [n["start_time"] for n in r["notes"]] == [s for _, s, _ in TUNE]
    assert r["bars"] == 3


def test_same_note_sung_twice_stays_two_notes(tmp_path):
    notes = [(60, i / 2, 0.5) for i in range(6)]
    assert len(transcribe_melody(take(tmp_path, notes), bpm=120)["notes"]) == 6


def test_smooth_singing_has_no_extra_notes_from_slides():
    notes, _ = sing_to_notes(sing([(m, 0.2 + s / 2, d / 2) for m, s, d in TUNE], SR, consonants=False), SR)
    assert [n["note"] for n in notes] == [m for m, _, _ in TUNE]


def test_given_key_moves_out_of_key_notes(tmp_path):
    path = take(tmp_path, [(60, 0, 1), (64, 1, 1), (67, 2, 1), (66, 3, 1), (60, 4, 2)])
    free = [n["pitch"] for n in transcribe_melody(path, bpm=120)["notes"]]
    assert free[3] == 66
    held = [n["pitch"] for n in transcribe_melody(path, bpm=120, key="C major")["notes"]]
    assert held[3] in (65, 67)


def test_notes_never_overlap_and_octaves_shift(tmp_path):
    r = transcribe_melody(take(tmp_path), octaves=-1)
    assert r["notes"][0]["pitch"] == 48
    for a, b in zip(r["notes"], r["notes"][1:]):
        assert a["start_time"] + a["duration"] <= b["start_time"] + 1e-6


def test_silence_is_refused(tmp_path):
    sf.write(tmp_path / "s.wav", np.zeros(SR), SR)
    with pytest.raises(ValueError, match="No sung notes"):
        transcribe_melody(tmp_path / "s.wav")


def test_keys_and_names():
    assert parse_key("Bbm") == (10, "minor")
    assert parse_key("F# minor") == (6, "minor")
    assert parse_key("c") == (0, "major")
    assert note_name(60) == "C3"
    with pytest.raises(ValueError):
        parse_key("H major")
