"""Let Ableton record its own output, then describe what it recorded.

Works on every edition and audio driver, because Live does the recording: an
audio track named "Claude Listen" takes the Main output (Resampling) or one
track as its input. Nothing is installed in Live.
"""
import os
import time

FILE_WAIT_SECONDS = 5.0
START_WAIT_SECONDS = 20.0  # up to a bar of launch quantization, plus any count-in


def describe(path, context):
    """The one place that turns a recording into a description."""
    try:
        from .listen import hear, sheet
    except ImportError:
        hear = None
    if hear is not None:
        numerator, denominator = context["signature"]
        # The recording starts on a bar line, at a tempo Live told us.
        known = {"first_downbeat_s": 0.0, "beats_per_bar": numerator * 4 / denominator}
        if 40 <= context["tempo"] <= 250:  # the range hear() accepts
            known["bpm"] = context["tempo"]
        heard = hear(path, **known)
        return {"text": sheet(heard), "metrics": heard["metrics"]}
    try:
        from .ears import analyze
    except ImportError as error:
        raise RuntimeError("The recording worked, but describing it needs numpy, scipy and soundfile") from error
    return analyze(path, bpm=context["tempo"])


def wait_for_file(path, sleep=time.sleep, clock=time.monotonic):
    """Live finishes writing the file shortly after the clip stops recording."""
    deadline = clock() + FILE_WAIT_SECONDS
    last = -1
    while True:
        size = os.path.getsize(path) if path and os.path.isfile(path) else -1
        if size > 44 and size == last:
            return path
        last = size
        if clock() >= deadline:
            raise RuntimeError("Ableton did not finish writing the recording: %s" % (path or "no file"))
        sleep(0.25)


def capture(send, bars=4, track_index=None, track_type="track", tap="post_mixer",
            sleep=time.sleep, clock=time.monotonic, cancelled=lambda: False):
    """Record whole bars and return (file path, context). Always tidies up in Live."""
    params = {"bars": bars, "tap": tap}
    if track_index is not None:
        params.update(track_index=track_index, track_type=track_type)
    context = send("start_listen", params)
    path = None
    try:
        seconds = context["beats"] * 60.0 / context["tempo"]
        deadline = clock() + seconds + START_WAIT_SECONDS
        while True:
            if cancelled():
                raise RuntimeError("Listening was cancelled")
            state = send("get_listen", {})
            if state["phase"] == "done":
                path = wait_for_file(state["file_path"], sleep, clock)
                break
            if state["phase"] == "stopped":
                raise RuntimeError("Recording stopped before it began; was playback stopped in Ableton?")
            if clock() >= deadline:
                raise RuntimeError("Recording did not finish in time")
            sleep(0.25)
    finally:
        try:
            context["cleanup"] = send("finish_listen", {})
        except Exception as error:
            if path is None:
                raise
            context["cleanup"] = {"problems": [str(error)]}
    return path, context


def listen(send, **options):
    path, context = capture(send, **options)
    result = {"file_path": path, "recorded": context}
    try:
        result["description"] = describe(path, context)
    except Exception as error:
        # The recording is still useful, so return it with the reason.
        result["description_error"] = str(error)
    return result
