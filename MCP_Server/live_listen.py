"""Record what Ableton is playing on Windows, then describe the sound.

Windows records only Ableton's output (see loopback.py), so the set gets no extra
track and no leftover clips. Letting Live record itself was tried first: Live
keeps those files locked on Windows, so nothing else can read them.
"""
import sys
import threading
import time
from pathlib import Path

MAX_SECONDS = 60.0
TAIL_SECONDS = 0.8  # covers the delay between a command and its sound
KEEP_RECORDINGS = 20
FOLDER = Path.home() / ".ableton-mcp" / "listens"


def describe(path, context):
    """The one place that turns a recording into a description."""
    try:
        from .listen import hear, sheet
    except ImportError:
        hear = None
    if hear is not None:
        numerator, denominator = context["signature"]
        # Live tells us the tempo. Where bar 1 falls has to be found by ear,
        # because the recording does not start exactly on a beat.
        known = {"beats_per_bar": numerator * 4 / denominator}
        if 40 <= context["tempo"] <= 250:  # the range hear() accepts
            known["bpm"] = context["tempo"]
        heard = hear(path, **known)
        return {"text": sheet(heard), "metrics": heard["metrics"]}
    try:
        from .ears import analyze
    except ImportError as error:
        raise RuntimeError("The recording worked, but describing it needs numpy, scipy and soundfile") from error
    return analyze(path, bpm=context["tempo"])


def _solo_only(send, track_index):
    """Solo one track. Returns a function that puts every solo button back."""
    before = send("get_tracks_overview", {})["tracks"]
    if not 0 <= track_index < len(before):
        raise ValueError("track_index out of range")
    target = before[track_index]
    if target["mute"]:
        raise ValueError("Track '%s' is muted, so there is nothing to hear" % target["name"])

    def set_solo(track, on):
        send("set_track_mixer", {"track_index": track["track_index"], "target_id": track["target_id"], "solo": on})

    def restore():
        problems = []
        # Previously soloed tracks first, so the full mix never jumps in between.
        for track in sorted(before, key=lambda t: not t["solo"]):
            if track["solo"] or track is target:
                try:
                    set_solo(track, track["solo"])
                except Exception as error:
                    problems.append("solo on '%s' could not be put back: %s" % (track["name"], error))
        return problems

    try:
        set_solo(target, True)
        for track in before:
            if track["solo"] and track is not target:
                set_solo(track, False)
    except Exception:
        restore()
        raise
    return target["name"], restore


def _new_file():
    FOLDER.mkdir(parents=True, exist_ok=True)
    for old in sorted(FOLDER.glob("listen-*.wav"))[:-(KEEP_RECORDINGS - 1)]:
        try:
            old.unlink()
        except OSError:
            pass  # still open somewhere; the next listen tries again
    return str(FOLDER / ("listen-%d.wav" % time.time_ns()))


def capture(send, bars=4, track_index=None, cancelled=lambda: False, recorder=None):
    """Record whole bars and return (file path, context). Always puts the set back."""
    if isinstance(bars, bool) or not isinstance(bars, int) or bars < 1:
        raise ValueError("bars must be a whole number, at least 1")
    if recorder is None:
        if sys.platform != "win32":
            raise RuntimeError("listen_to_ableton needs Windows; on a Mac use record_audio")
        from . import loopback
        pid = loopback.find_ableton()
        recorder = lambda *args, **kwargs: loopback.record(pid, *args, **kwargs)
    song = send("get_transport", {})
    signature = [song["signature_numerator"], song["signature_denominator"]]
    seconds = bars * signature[0] * 4 / signature[1] * 60 / song["tempo"]
    if seconds > MAX_SECONDS:
        raise ValueError("%d bars last %.0f seconds at this tempo; the limit is %d" % (bars, seconds, MAX_SECONDS))
    context = {"source": "main", "bars": bars, "tempo": song["tempo"], "signature": signature,
               "started_playback": not song["is_playing"], "problems": []}
    restore = None
    path = _new_file()
    ready, outcome, abort = threading.Event(), {}, threading.Event()

    def work():
        try:
            outcome["report"] = recorder(seconds + TAIL_SECONDS, path, started=ready.set,
                                         cancelled=lambda: abort.is_set() or cancelled())
        except Exception as error:
            outcome["error"] = error
        finally:
            ready.set()

    worker = threading.Thread(target=work, daemon=True)
    playing = False
    try:
        if track_index is not None:
            context["source"], restore = _solo_only(send, track_index)
        worker.start()
        ready.wait()
        if "error" not in outcome and context["started_playback"]:
            playing = True
            send("start_playback", {})
        worker.join()
    finally:
        abort.set()
        if worker.ident is not None:
            worker.join()
        if playing:
            try:
                send("stop_playback", {})
            except Exception as error:
                context["problems"].append("playback could not be stopped: %s" % error)
        if restore:
            context["problems"] += restore()
    if "error" in outcome:
        raise outcome["error"]
    return path, context


def listen(send, **options):
    path, context = capture(send, **options)
    result = {"file_path": path, "recorded": context}
    try:
        result["description"] = describe(path, context)
    except Exception as error:
        # The recording is still useful, so return it with the reason.
        result["description_error"] = str(error)
        if "silent" in str(error):
            result["hint"] = ("Nothing was heard. Check that something plays at this point in the set, and that "
                              "Ableton's audio driver is MME/DirectX, because ASIO cannot be heard this way.")
    return result
