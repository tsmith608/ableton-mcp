import pytest
from MCP_Server import samples


@pytest.fixture
def library(tmp_path, monkeypatch):
    for name in ("packs/House/loops/HS_drum_loop_124_tops.wav", "packs/House/HS_bass_loop_124bpm_F#min.wav",
                 "packs/Trap/one_shots/TR_kick_808_A.wav", "packs/Trap/TR_synth_loop_140_Bbmaj.wav",
                 "packs/Trap/.hidden.wav", "packs/Trap/cover.jpg"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    monkeypatch.setenv("ABLETON_MCP_SAMPLE_DIRS", str(tmp_path))


def names(**kw):
    return [s["name"] for s in samples.search(**kw)["samples"]]


def test_search_filters(library):
    assert len(names()) == 4
    assert names(query="house drum") == ["HS_drum_loop_124_tops.wav"]
    assert names(bpm=126) == ["HS_bass_loop_124bpm_F#min.wav", "HS_drum_loop_124_tops.wav"]
    assert names(key="F#m") == names(key="Gb minor") == ["HS_bass_loop_124bpm_F#min.wav"]
    assert names(key="A#") == ["TR_synth_loop_140_Bbmaj.wav"]
    assert names(kind="one_shot") == ["TR_kick_808_A.wav"]


def test_808_is_not_a_tempo_and_limit_reports_total(library):
    assert samples.search(query="808")["samples"][0]["bpm"] is None
    result = samples.search(limit=1)
    assert result["matches"] == 4 and len(result["samples"]) == 1


def test_bad_input_and_missing_folder(library, monkeypatch, tmp_path):
    with pytest.raises(ValueError): samples.search(key="H")
    with pytest.raises(ValueError): samples.search(kind="drum")
    monkeypatch.setenv("ABLETON_MCP_SAMPLE_DIRS", str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="No sample folder"): samples.search()


@pytest.mark.parametrize("name", ["Lead_150_Bpm_Cm.wav", "150_Bpm_Lead.wav", "Lead 150 BPM.wav", "Lead-150bpm.wav"])
def test_tempo_spellings(name):
    assert samples.describe(samples.Path(name))[0] == 150


@pytest.mark.parametrize("form", ['<UserFolderInfo Id="%d" Path="%s/%s" DisplayName="x" />',
                                  '<UserFolderInfo Id="%d"><Path Value="%s/%s" /></UserFolderInfo>'])
def test_ableton_sidebar_folders_are_searched_once(tmp_path, monkeypatch, form):
    monkeypatch.delenv("ABLETON_MCP_SAMPLE_DIRS", raising=False)
    monkeypatch.setattr(samples.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(samples, "DRIVE_FOLDER", tmp_path / "Samples")
    for name in ("Splice/kick.wav", "Drums & Bass/snare.wav", "Drums & Bass/more/hat.wav"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"")
    old, new = tmp_path / "Live 11", tmp_path / "Live 12"
    for live, names in ((old, ["gone"]), (new, ["Drums &amp; Bass", "Drums &amp; Bass/more", "gone"])):
        live.mkdir()
        entries = "".join(form % (i, tmp_path, n) for i, n in enumerate(names))
        (live / "Library.cfg").write_text("<Ableton><ContentLibrary>%s</ContentLibrary></Ableton>" % entries)
    import os
    os.utime(old / "Library.cfg", (1, 1))
    monkeypatch.setattr(samples, "_live_preference_dirs", lambda: [old, new])
    assert sorted(s["name"] for s in samples.search()["samples"]) == ["hat.wav", "kick.wav", "snare.wav"]


def test_samples_folder_on_the_drive_is_searched(tmp_path, monkeypatch):
    monkeypatch.delenv("ABLETON_MCP_SAMPLE_DIRS", raising=False)
    monkeypatch.setattr(samples.Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(samples, "ableton_folders", lambda: [])
    monkeypatch.setattr(samples, "DRIVE_FOLDER", tmp_path / "Samples")
    (tmp_path / "Samples" / "Wave Point").mkdir(parents=True)
    (tmp_path / "Samples" / "Wave Point" / "clap.wav").write_bytes(b"")
    assert names() == ["clap.wav"]
