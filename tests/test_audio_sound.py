"""Clip pitch/gain/warp and loading files into Simpler."""
import types

import pytest

from tests.test_remote_script_bridge import _load_script_module, make_instance


@pytest.fixture
def live(tmp_path):
    rs = _load_script_module(); inst = make_instance(rs)
    clip = types.SimpleNamespace(name="Bass", is_audio_clip=True, is_midi_clip=False, warping=False, warp_mode=0,
                                 available_warp_modes=[0, 1, 2, 3, 4, 6], pitch_coarse=0, pitch_fine=0, gain=.4,
                                 gain_display_string="0.0 dB", length=4.0, looping=False, start_marker=.5, end_marker=2.0,
                                 loop_start=.5, loop_end=2.0, sample_length=441000, sample_rate=44100, sample_to_beat_time=lambda n: n / 44100.0)
    dev = types.SimpleNamespace(name="Simpler", class_name="OriginalSimpler", voices=4, retrigger=False,
                                playback_mode=0, sample=None, parameters=[], can_have_chains=False)
    track = types.SimpleNamespace(name="T", devices=[dev], arrangement_clips=[clip],
                                  clip_slots=[types.SimpleNamespace(has_clip=True, clip=clip)])
    inst._song = types.SimpleNamespace(tracks=[track])
    wav = tmp_path / "chord.wav"; wav.write_bytes(b"RIFF")
    clip_args = {"track_index": 0, "target_id": inst._identity_for(track), "clip_index": 0, "clip_id": inst._identity_for(clip)}
    dev_args = {"track_index": 0, "target_id": inst._identity_for(track), "device_id": inst._identity_for(dev), "path": str(wav)}
    return rs, inst, clip, dev, clip_args, dev_args


@pytest.mark.parametrize("location", ["session", "arrangement"])
def test_edits_pitch_gain_and_warp(live, location):
    rs, inst, clip, dev, args, _ = live
    op = inst._cmd_edit_audio_clip(dict(args, location=location, warping=True, warp_mode="complex_pro", pitch_coarse=-3, pitch_fine=20, gain=.3))
    result = op.poll(); op.close()
    assert (clip.warping, clip.warp_mode, clip.pitch_coarse, clip.pitch_fine, clip.gain) == (True, 6, -3, 20, .3)
    assert result["pitch_coarse"] == -3 and result["length"] == 4.0


@pytest.mark.parametrize("bad", [{}, {"gain": 2}, {"pitch_coarse": 1.5}, {"pitch_coarse": 60}, {"warp_mode": "complex"},
                                 {"warp_mode": "nope", "warping": True}, {"warping": 1}, {"color": 3}, {"gain": .2, "clip_id": "stale"}])
def test_refuses_bad_clip_edits_without_writing(live, bad):
    rs, inst, clip, dev, args, _ = live
    before = dict(vars(clip))
    with pytest.raises(ValueError): inst._cmd_edit_audio_clip(dict(args, location="session", **bad) if "clip_id" not in bad else dict(args, location="session", gain=.2, clip_id="stale"))
    assert vars(clip) == before


def test_loads_a_file_and_waits_for_live(live):
    rs, inst, clip, dev, _, args = live
    asked = []
    dev.replace_sample = asked.append
    op = inst._cmd_load_simpler_sample(args)
    assert asked == [args["path"]] and op.poll() is rs._WAIT_FOR_TICK
    dev.sample = types.SimpleNamespace(file_path=args["path"], length=10, sample_rate=44100)
    assert op.poll()["file_path"] == args["path"]; op.close()


def test_simpler_load_refusals(live, tmp_path):
    rs, inst, clip, dev, _, args = live
    with pytest.raises(rs.CommandFailure, match="12.4"): inst._cmd_load_simpler_sample(args)
    dev.replace_sample = lambda path: pytest.fail("must not load")
    other = tmp_path / "set.als"; other.write_bytes(b"x")
    for path in ("chord.wav", str(tmp_path / "missing.wav"), str(other), None):
        with pytest.raises(ValueError): inst._cmd_load_simpler_sample(dict(args, path=path))
    dev.class_name = "AutoFilter"
    with pytest.raises(ValueError, match="not Simpler"): inst._cmd_load_simpler_sample(args)


@pytest.mark.parametrize("warping, end", [(False, 10.0), (True, 20.0)])
def test_whole_file_covers_the_sample_in_the_right_unit(live, warping, end):
    rs, inst, clip, dev, args, _ = live
    clip.sample_to_beat_time = lambda n: n / 22050.0
    clip.warping = not warping
    op = inst._cmd_edit_audio_clip(dict(args, location="session", warping=warping, whole_file=True))
    assert op.poll() is rs._WAIT_FOR_TICK
    result = op.poll(); op.close()
    assert (result["start_marker"], result["end_marker"], clip.loop_start, clip.loop_end) == (0, end, 0, end)


def test_whole_file_reports_markers_live_refused(live):
    rs, inst, clip, dev, args, _ = live
    op = inst._cmd_edit_audio_clip(dict(args, location="session", whole_file=True))
    op.poll(); clip.end_marker = 5.0
    with pytest.raises(rs.CommandFailure, match="whole file"): op.poll()
    op.close(True)
