import types
import wave

import pytest

from MCP_Server import live_listen as listening
from tests.test_remote_script_bridge import _load_script_module, make_instance


class Route:
    def __init__(self, name, category="", attached=None):
        self.display_name, self.category, self.attached_object = name, category, attached


class Slot:
    def __init__(self, song):
        self.song, self.clip, self.is_triggered, self.fired = song, None, False, None

    has_clip = property(lambda self: self.clip is not None)

    def fire(self, length, quantization):
        self.fired, self.is_triggered, self.song.is_playing = (length, quantization), True, True

    def start(self):
        self.is_triggered = False
        self.clip = types.SimpleNamespace(is_recording=True, file_path="")

    def delete_clip(self):
        self.clip = None


class Track:
    has_audio_input = can_be_armed = True

    def __init__(self, song, name):
        self.name, self.arm, self.mute, self.stopped = name, False, False, 0
        self.current_monitoring_state = 1
        self.clip_slots = [Slot(song), Slot(song)]
        self.available_input_routing_types = [Route("Ext. In", "RoutingTypeCategory.external"),
                                              Route("Neuaufnahme", "RoutingTypeCategory.resampling")]
        self.available_input_routing_types += [Route("1-Drums", "track", t) for t in song.tracks]
        self.input_routing_type = self.available_input_routing_types[0]
        self.available_input_routing_channels = [Route("Pre FX"), Route("Post FX"), Route("Post Mixer")]
        self.input_routing_channel = self.available_input_routing_channels[0]

    def stop_all_clips(self):
        self.stopped += 1


class Song:
    tempo, signature_numerator, signature_denominator = 120.0, 4, 4
    is_playing = record_mode = False
    file_path = ""

    def __init__(self):
        self.tracks, self.return_tracks, self.master_track = [], [], types.SimpleNamespace(name="Main")
        self.tracks.append(Track(self, "Drums"))
        self.view = types.SimpleNamespace(selected_track=self.tracks[0])
        self.limit = 16

    def create_audio_track(self, index):
        if len(self.tracks) >= self.limit:
            raise RuntimeError("Track limit reached")
        self.tracks.append(Track(self, "Audio"))
        self.view.selected_track = self.tracks[-1]

    def delete_track(self, index):
        del self.tracks[index]

    def stop_playing(self):
        self.is_playing = False


@pytest.fixture
def live(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    rs = _load_script_module()
    inst = make_instance(rs)
    inst._song = Song()
    return rs, inst, inst._song


def run(rs, inst, **params):
    operation = inst._cmd_start_listen(params)
    try:
        while True:
            result = operation.poll()
            if result is not rs._WAIT_FOR_TICK:
                operation.close()
                return result
    except Exception:
        operation.close(failed=True)
        raise


def test_main_is_recorded_silently_and_the_set_is_put_back(live):
    rs, inst, song = live
    result = run(rs, inst, bars=2)
    drums, listener = song.tracks
    assert listener.name == rs.LISTEN_TRACK_NAME and result["track_created"]
    assert listener.input_routing_type.display_name == "Neuaufnahme"  # found by category, not English name
    assert listener.arm and listener.mute and listener.current_monitoring_state == rs.MONITORING_OFF
    assert listener.clip_slots[0].fired == (8.0, 4)
    assert song.view.selected_track is drums
    assert inst._cmd_get_listen({})["phase"] == "waiting"
    listener.clip_slots[0].start()
    assert inst._cmd_get_listen({})["phase"] == "recording"
    listener.clip_slots[0].clip.is_recording = False
    listener.clip_slots[0].clip.file_path = "C:\\take.wav"
    assert inst._cmd_get_listen({}) == {"phase": "done", "file_path": "C:\\take.wav"}
    report = inst._cmd_finish_listen({})
    assert not listener.arm and not song.is_playing and listener.stopped
    # Deleting is off by default, so the clip stays and the report says so.
    assert report == {"track_left": True, "clip_left": True, "problems": []}
    assert not drums.arm and not drums.mute


def test_track_and_playback_are_reused_and_left_running(live):
    rs, inst, song = live
    song.is_playing = True
    run(rs, inst, bars=1)
    song.tracks[1].clip_slots[0].start()
    song.tracks[1].clip_slots[0].clip.is_recording = False
    inst._cmd_finish_listen({})
    assert song.is_playing
    result = run(rs, inst, bars=1, track_index=0, tap="post_fx")
    assert len(song.tracks) == 2 and result["slot_index"] == 1 and result["source"] == "Drums"
    assert song.tracks[1].input_routing_type.attached_object is song.tracks[0]
    assert song.tracks[1].input_routing_channel.display_name == "Post FX"


def test_own_clip_is_cleared_only_when_deleting_is_allowed(live, monkeypatch):
    rs, inst, song = live
    allowed = rs.validate_safety_config({"allow": {"delete": True}, "saved_set_allow": {"delete": True}})
    monkeypatch.setattr(rs, "load_safety_config", lambda: allowed)
    run(rs, inst, bars=1)
    other = song.tracks[1].clip_slots[1]
    other.start()
    song.tracks[1].clip_slots[0].start()
    assert inst._cmd_finish_listen({})["clip_left"] is False
    assert song.tracks[1].clip_slots[0].clip is None and other.clip is not None


def test_no_free_track_is_explained(live):
    rs, inst, song = live
    song.limit = 1
    with pytest.raises(rs.CommandFailure, match="16 tracks"):
        inst._cmd_start_listen({})
    assert len(song.tracks) == 1


def test_failed_start_removes_the_new_track(live):
    rs, inst, song = live
    operation = inst._cmd_start_listen({"track_index": 0})
    song.tracks[1].available_input_routing_channels = []
    assert operation.poll() is rs._WAIT_FOR_TICK
    with pytest.raises(rs.CommandFailure, match="not offered"):
        operation.poll()
    operation.close(failed=True)
    assert [t.name for t in song.tracks] == ["Drums"]


def test_full_listener_is_kept_and_disarmed(live):
    rs, inst, song = live
    run(rs, inst, bars=1)
    inst._cmd_finish_listen({})
    for slot in song.tracks[1].clip_slots:
        slot.start()
        slot.clip.is_recording = False
    with pytest.raises(rs.CommandFailure, match="earlier recording"):
        run(rs, inst, bars=1)
    assert len(song.tracks) == 2 and not song.tracks[1].arm


@pytest.mark.parametrize("params", [{"bars": 0}, {"bars": 31}, {"bars": True}, {"tap": "x"}, {"path": "x"}])
def test_bad_requests_change_nothing(live, params):
    rs, inst, song = live
    with pytest.raises(ValueError):
        inst._cmd_start_listen(params)
    assert len(song.tracks) == 1


def test_finish_works_after_a_script_reload(live):
    rs, inst, song = live
    run(rs, inst, bars=1)
    inst._listen = None
    inst._cmd_finish_listen({})
    assert not song.tracks[1].arm


class FakeLive:
    def __init__(self, phases, path=""):
        self.phases, self.path, self.sent = list(phases), str(path), []

    def __call__(self, command, params):
        self.sent.append(command)
        if command == "start_listen":
            return {"beats": 4.0, "tempo": 120.0, "bars": 1, "signature": [4, 4]}
        if command == "get_listen":
            phase = self.phases.pop(0) if len(self.phases) > 1 else self.phases[0]
            return {"phase": phase, "file_path": self.path}
        return {"track_left": True, "clip_left": True, "problems": []}


def write_wav(path):
    np = pytest.importorskip("numpy")
    tone = (np.sin(np.arange(96000) * 2 * np.pi * 440 / 48000) * 8000).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(2); out.setsampwidth(2); out.setframerate(48000)
        out.writeframes(np.repeat(tone, 2).tobytes())


def test_listen_returns_the_file_and_a_description(tmp_path):
    pytest.importorskip("scipy"); pytest.importorskip("soundfile")
    write_wav(tmp_path / "take.wav")
    live = FakeLive(["waiting", "recording", "done"], tmp_path / "take.wav")
    result = listening.listen(live, bars=1, sleep=lambda s: None)
    assert result["file_path"] == live.path and result["description"]
    assert live.sent[-1] == "finish_listen"


def test_missing_analysis_still_returns_the_recording(tmp_path, monkeypatch):
    write_wav(tmp_path / "take.wav")
    monkeypatch.setattr(listening, "describe", lambda *a: (_ for _ in ()).throw(RuntimeError("needs numpy")))
    result = listening.listen(FakeLive(["done"], tmp_path / "take.wav"), sleep=lambda s: None)
    assert result["description_error"] == "needs numpy" and result["file_path"]


@pytest.mark.parametrize("phase, cancelled", [("stopped", False), ("recording", True), ("recording", False), ("done", False)])
def test_every_failure_still_tidies_up(phase, cancelled):
    live, now = FakeLive([phase], "/missing.wav"), [0.0]
    def sleep(seconds): now[0] += seconds
    with pytest.raises(RuntimeError):
        listening.capture(live, sleep=sleep, clock=lambda: now[0], cancelled=lambda: cancelled)
    assert live.sent[-1] == "finish_listen"


def test_full_description_gets_the_known_tempo_and_bar_line(monkeypatch):
    calls = []
    def hear(path, **known):
        calls.append(known)
        return {"metrics": {"lufs": -14.0}}
    fake = types.SimpleNamespace(hear=hear, sheet=lambda heard: "a loop")
    monkeypatch.setitem(__import__("sys").modules, "MCP_Server.listen", fake)
    result = listening.describe("take.wav", {"tempo": 90.0, "signature": [6, 8]})
    assert result == {"text": "a loop", "metrics": {"lufs": -14.0}}
    assert calls == [{"bpm": 90.0, "first_downbeat_s": 0.0, "beats_per_bar": 3.0}]
