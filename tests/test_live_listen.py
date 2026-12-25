import types
import wave

import pytest

from MCP_Server import live_listen as listening


class FakeLive:
    def __init__(self, playing=False, solo=(), mute=(), fail=()):
        self.playing, self.solo, self.mute, self.fail = playing, set(solo), set(mute), set(fail)
        self.sent = []

    def __call__(self, command, params):
        self.sent.append(command)
        if command in self.fail:
            raise RuntimeError(command + " refused")
        if command == "get_transport":
            return {"tempo": 120.0, "signature_numerator": 4, "signature_denominator": 4, "is_playing": self.playing}
        if command == "get_tracks_overview":
            return {"tracks": [{"track_index": i, "target_id": str(i), "name": "T%d" % i,
                                "solo": i in self.solo, "mute": i in self.mute} for i in range(3)]}
        if command == "set_track_mixer":
            assert params["target_id"] == str(params["track_index"])
            (self.solo.add if params["solo"] else self.solo.discard)(params["track_index"])
        if command in ("start_playback", "stop_playback"):
            self.playing = command == "start_playback"


class Recorder:
    def __init__(self, live, error=None):
        self.live, self.error, self.heard = live, error, None

    def __call__(self, seconds, path, started, cancelled):
        started()
        if self.error:
            raise self.error
        for _ in range(200):
            if self.live.playing:
                break
            __import__("time").sleep(0.005)
        self.heard = (seconds, self.live.playing, set(self.live.solo))
        with wave.open(path, "wb") as out:
            out.setnchannels(2); out.setsampwidth(2); out.setframerate(44100)
            out.writeframes(bytes(4 * 100))


@pytest.fixture(autouse=True)
def folder(monkeypatch, tmp_path):
    monkeypatch.setattr(listening, "FOLDER", tmp_path / "listens")
    return tmp_path / "listens"


def test_stopped_set_is_played_recorded_and_stopped_again():
    live = FakeLive(); recorder = Recorder(live)
    path, context = listening.capture(live, bars=2, recorder=recorder)
    assert recorder.heard == (4.0 + listening.TAIL_SECONDS, True, set())
    assert not live.playing and context["started_playback"] and context["problems"] == []


def test_running_set_is_left_running():
    live = FakeLive(playing=True)
    listening.capture(live, recorder=Recorder(live))
    assert live.playing and "start_playback" not in live.sent and "stop_playback" not in live.sent


@pytest.mark.parametrize("before", [set(), {0, 2}, {1}, {1, 2}])
def test_one_track_is_soloed_and_solos_are_put_back(before):
    live = FakeLive(playing=True, solo=before); recorder = Recorder(live)
    _, context = listening.capture(live, track_index=1, recorder=recorder)
    assert recorder.heard[2] == {1} and live.solo == before and context["source"] == "T1"


def test_failed_recording_puts_everything_back():
    live = FakeLive(solo={0})
    with pytest.raises(RuntimeError, match="broken"):
        listening.capture(live, track_index=1, recorder=Recorder(live, RuntimeError("broken")))
    assert live.solo == {0} and not live.playing


def test_failed_start_puts_solo_back():
    live = FakeLive(solo={0}, fail={"start_playback"})
    recorder = Recorder(live)
    with pytest.raises(RuntimeError, match="refused"):
        listening.capture(live, track_index=1, recorder=recorder)
    assert live.solo == {0}


@pytest.mark.parametrize("options", [{"bars": 0}, {"bars": True}, {"bars": 31}, {"track_index": 9}, {"track_index": 2}])
def test_bad_requests_change_nothing(options):
    live = FakeLive(mute={2})
    with pytest.raises(ValueError):
        listening.capture(live, recorder=Recorder(live), **options)
    assert not {"set_track_mixer", "start_playback"} & set(live.sent)


def test_old_recordings_are_cleared(folder):
    live = FakeLive(playing=True)
    for _ in range(listening.KEEP_RECORDINGS + 3):
        path, _ = listening.capture(live, recorder=Recorder(live))
    files = [str(f) for f in folder.iterdir()]
    assert len(files) == listening.KEEP_RECORDINGS and path in files


def test_silence_is_explained():
    pytest.importorskip("soundfile")
    live = FakeLive()
    result = listening.listen(live, recorder=Recorder(live))
    assert "silent" in result["description_error"] and "ASIO" in result["hint"]


def test_description_gets_the_known_tempo(monkeypatch):
    calls = []
    def hear(path, **known):
        calls.append(known)
        return {"metrics": {"lufs": -14.0}}
    monkeypatch.setitem(__import__("sys").modules, "MCP_Server.listen",
                        types.SimpleNamespace(hear=hear, sheet=lambda heard: "a loop"))
    result = listening.describe("take.wav", {"tempo": 90.0, "signature": [6, 8]})
    assert result == {"text": "a loop", "metrics": {"lufs": -14.0}}
    assert calls == [{"bpm": 90.0, "beats_per_bar": 3.0}]
