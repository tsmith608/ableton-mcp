"""Beatboxing to drums, on synthesised mouth sounds with known patterns."""

import pytest

np = pytest.importorskip("numpy")
signal = pytest.importorskip("scipy.signal")

from MCP_Server.voice.beatbox import transcribe, find_hits
from MCP_Server.voice.midi_file import write_midi
from MCP_Server.voice.timing import fit_grid

SR = 44100


def band(noise, lo, hi):
    return signal.sosfilt(signal.butter(2, [lo, hi], "band", fs=SR, output="sos"), noise)


def mouth(drum, rng, person):
    """One mouth drum. ``person`` shifts the colour of every sound."""
    n = int(0.3 * SR)
    t = np.arange(n) / SR
    noise = rng.normal(size=n)
    tone = person["pitch"] * rng.uniform(0.95, 1.05)
    bright = person["bright"] * rng.uniform(0.93, 1.07)
    if drum == "kick":
        sweep = np.cumsum(tone * (0.6 + 1.0 * np.exp(-t / 0.02))) / SR
        y = np.sin(2 * np.pi * sweep) * np.exp(-t / 0.045) + 0.25 * band(noise, 200, 1500) * np.exp(-t / 0.008)
    elif drum == "snare":
        y = 0.8 * band(noise, 900 * bright, 5000 * bright) * np.exp(-t / 0.05)
        y += 0.25 * band(noise, 200, 700) * np.exp(-t / 0.02)
    else:
        ring = 0.022 if drum == "hat" else 0.13
        y = 0.35 * band(noise, 6000 * bright, 12000 * bright) * np.exp(-t / ring)
    y *= np.minimum(1, t / 0.002)
    return y * 10 ** (rng.normal(0, 1.5) / 20)


def perform(pattern, bpm, bars, seed=0, jitter=0.010, drift=0.0, swing=50, noise=0.002, lead=0.7):
    """``pattern`` maps drum to a 16-character row, or 32 for two bars."""
    rng = np.random.default_rng(seed)
    person = {"pitch": rng.uniform(85, 150), "bright": rng.uniform(0.85, 1.15)}
    size = len(next(iter(pattern.values())))
    s16, now, truth = 60 / bpm / 4, lead, []
    out = np.zeros(int((lead + bars * 16 * s16 * (1 + abs(drift)) + 1) * SR))
    for step in range(bars * 16):
        for drum, row in pattern.items():
            if row[step % size] == "x":
                late = (swing - 50) / 50 * s16 if step % 2 else 0
                at = now + late + rng.normal(0, jitter)
                y = mouth(drum, rng, person)
                i = int(at * SR)
                out[i:i + y.size] += y
                truth.append((step, drum))
        now += s16 * (1 + drift * step / (bars * 16))
    out += noise * rng.normal(size=out.size)
    return 0.5 * out / np.abs(out).max(), truth


def loop_of(result):
    names = {36: "kick", 38: "snare", 42: "hat", 46: "open_hat"}
    return {(int(np.floor(n["start_time"] * 4 + 1e-6)), names[n["pitch"]]) for n in result["loop"]["notes"]}


def wanted(pattern):
    return {(i, d) for d, row in pattern.items() for i, c in enumerate(row) if c == "x"}


# One mouth makes one sound at a time, so no two drums share a step.
ROCK = {"kick": "x.......x.......", "snare": "....x.......x...", "hat": "..x...x...x...x."}
BOOM_BAP = {"kick": "x......x..x.....", "snare": "....x.......x...", "hat": "..x...x.......x."}
TWO_BAR = {"kick": "x.....x...x.....x..x......x.....", "snare": "....x.......x.......x.......x.x.",
           "hat": "..x.....x.....x...x...x.x......."}
OPEN = {"kick": "x.....x...x.....", "snare": "....x.......x...", "hat": "..x.....x.......", "open_hat": "..............x."}


@pytest.mark.parametrize("pattern,bpm", [(ROCK, 120), (BOOM_BAP, 92), (TWO_BAR, 100), (OPEN, 110)])
@pytest.mark.parametrize("seed", range(4))
def test_pattern_is_recovered(pattern, bpm, seed):
    x, _ = perform(pattern, bpm, 8, seed)
    r = transcribe(samples=x, sr=SR)
    assert r["bpm"] == pytest.approx(bpm, rel=0.02), r["loop"]["text"]
    assert loop_of(r) == wanted(pattern), r["loop"]["text"]


def test_follows_a_performer_who_speeds_up():
    x, _ = perform(BOOM_BAP, 95, 8, 1, drift=-0.08)
    assert loop_of(transcribe(samples=x, sr=SR)) == wanted(BOOM_BAP)


def test_swing_is_measured():
    funk = {"kick": "x..x......x.....", "snare": "....x.......x...", "hat": ".x....xx.x....xx"}
    x, _ = perform(funk, 95, 8, 2, swing=60, jitter=0.006)
    r = transcribe(samples=x, sr=SR)
    assert 56 <= r["swing_percent"] <= 64
    assert loop_of(r) == wanted(funk)


def test_breaths_are_not_drums():
    x, truth = perform(ROCK, 100, 4, 3, lead=2.0)
    n = int(0.5 * SR)
    breath = 0.15 * band(np.random.default_rng(0).normal(size=n), 800, 5000) * np.sin(np.pi * np.arange(n) / n) ** 2
    x[int(0.8 * SR):int(0.8 * SR) + n] += breath
    assert len(find_hits(x, SR)) == len(truth)


def test_silence_is_reported():
    with pytest.raises(ValueError):
        transcribe(samples=np.zeros(SR * 3), sr=SR)


def test_known_tempo_is_used():
    times = np.arange(32) * 0.25
    assert fit_grid(times, bpm=60).bpm == pytest.approx(60, rel=0.01)


def test_reads_the_sound_of_a_video(tmp_path):
    av = pytest.importorskip("av")
    x, _ = perform(ROCK, 120, 4)
    path = tmp_path / "take.mp4"
    with av.open(str(path), "w") as out:
        video = out.add_stream("mpeg4", rate=10)
        video.codec_context.width = video.codec_context.height = 64
        video.codec_context.pix_fmt = "yuv420p"
        audio = out.add_stream("aac", rate=SR, layout="mono")
        for _ in range(5):
            out.mux(video.encode(av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), "rgb24")))
        frame = av.AudioFrame.from_ndarray(x.astype(np.float32)[None], "fltp", "mono")
        frame.sample_rate = SR
        out.mux(audio.encode(frame))
        out.mux(video.encode(None))
        out.mux(audio.encode(None))
    assert loop_of(transcribe(path)) == wanted(ROCK)


def test_midi_file_round_trip(tmp_path):
    mido = pytest.importorskip("mido")
    notes = [{"pitch": 36, "start_time": 0, "duration": 0.25, "velocity": 100},
             {"pitch": 38, "start_time": 1, "duration": 0.25, "velocity": 90}]
    write_midi(tmp_path / "a.mid", notes, 97.5, drums=True, length_beats=4)
    mid = mido.MidiFile(tmp_path / "a.mid")
    now, seen = 0, []
    for m in mid.tracks[0]:
        now += m.time
        if m.type == "note_on":
            seen.append((now / mid.ticks_per_beat, m.note, m.velocity, m.channel))
    assert seen == [(0, 36, 100, 9), (1, 38, 90, 9)]
    assert now == 4 * mid.ticks_per_beat


def test_even_eighths_are_not_called_triplets():
    four = {"kick": "x...x...x...x...", "hat": "..x...x...x...x."}
    x, _ = perform(four, 126, 8, 0, jitter=0.02)
    assert loop_of(transcribe(samples=x, sr=SR)) == {(0, "kick"), (2, "hat"), (4, "kick"), (6, "hat"), (8, "kick"),
                                                     (10, "hat"), (12, "kick"), (14, "hat")}


def test_triplets_are_found_when_the_tempo_is_given():
    times = np.sort(np.concatenate([np.arange(32) * 0.6, np.arange(32) * 0.6 + 0.4]))
    assert fit_grid(times, bpm=100).steps_per_beat == 3


def test_server_tool_returns_json(tmp_path):
    import asyncio
    import json
    pytest.importorskip("av")
    sf = pytest.importorskip("soundfile")
    from MCP_Server.server import transcribe_beatbox
    x, _ = perform(ROCK, 120, 4)
    sf.write(tmp_path / "take.wav", x, SR)
    result = json.loads(asyncio.run(transcribe_beatbox(None, str(tmp_path / "take.wav"))))
    assert loop_of(result) == wanted(ROCK)
