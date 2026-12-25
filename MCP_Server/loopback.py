"""Record what one Windows program is playing, without touching the program.

Uses the process loopback capture built into Windows 10 2004 and later. It hears
only that program, not calls, browsers or system sounds. It cannot hear a program
that plays through an ASIO driver, because ASIO bypasses the Windows mixer.

    python loopback.py [seconds] [out.wav]      records Ableton Live
"""
import ctypes as C
import sys
import threading
import time
import uuid
import wave

RATE, CHANNELS, SAMPLE_BYTES = 44100, 2, 2
FRAME_BYTES = CHANNELS * SAMPLE_BYTES
ACTIVATE_TIMEOUT = 5.0


class GUID(C.Structure):
    _fields_ = [("raw", C.c_ubyte * 16)]

    @classmethod
    def of(cls, text):
        return cls((C.c_ubyte * 16)(*uuid.UUID(text).bytes_le))


IUNKNOWN = "00000000-0000-0000-C000-000000000046"
IAGILE = "94ea2b94-e9cc-49e0-c0ff-ee64ca8f5b90"  # lets Windows call back on any thread
IHANDLER = "41D949AB-9862-444A-80F6-C261334DA5EB"
IAUDIOCLIENT = "1CB9AD4C-DBFA-4c32-B178-C2F568A703B2"
ICAPTURE = "C8ADBD64-E71E-48a0-A4DE-185C395CD317"


class ActivationParams(C.Structure):
    _fields_ = [("type", C.c_int32), ("pid", C.c_uint32), ("mode", C.c_int32)]


class PropVariant(C.Structure):  # VT_BLOB layout
    _fields_ = [("vt", C.c_uint16), ("reserved", C.c_uint16 * 3), ("size", C.c_uint32), ("data", C.c_void_p)]


class WaveFormat(C.Structure):
    _pack_ = 1
    _layout_ = "ms"
    _fields_ = [("tag", C.c_uint16), ("channels", C.c_uint16), ("rate", C.c_uint32), ("bytes_per_sec", C.c_uint32),
                ("block", C.c_uint16), ("bits", C.c_uint16), ("extra", C.c_uint16)]


class ProcessEntry(C.Structure):
    _fields_ = [("size", C.c_uint32), ("usage", C.c_uint32), ("pid", C.c_uint32), ("heap", C.c_size_t),
                ("module", C.c_uint32), ("threads", C.c_uint32), ("parent", C.c_uint32), ("priority", C.c_int32),
                ("flags", C.c_uint32), ("name", C.c_wchar * 260)]


def find_ableton():
    """Process id of the running Ableton Live."""
    kernel = C.WinDLL("kernel32", use_last_error=True)
    kernel.CreateToolhelp32Snapshot.restype = C.c_void_p
    kernel.CreateToolhelp32Snapshot.argtypes = [C.c_uint32, C.c_uint32]
    for name in ("Process32FirstW", "Process32NextW"):
        getattr(kernel, name).argtypes = [C.c_void_p, C.POINTER(ProcessEntry)]
    kernel.CloseHandle.argtypes = [C.c_void_p]
    snapshot = kernel.CreateToolhelp32Snapshot(2, 0)
    entry = ProcessEntry(size=C.sizeof(ProcessEntry))
    found = []
    try:
        more = kernel.Process32FirstW(snapshot, C.byref(entry))
        while more:
            if entry.name.lower().startswith("ableton live") and entry.name.lower().endswith(".exe"):
                found.append(entry.pid)
            more = kernel.Process32NextW(snapshot, C.byref(entry))
    finally:
        kernel.CloseHandle(snapshot)
    if len(found) != 1:
        raise RuntimeError("Expected one running Ableton Live, found %d" % len(found))
    return found[0]


def _check(result, what):
    if result < 0:
        raise RuntimeError("%s failed (0x%08X)" % (what, result & 0xFFFFFFFF))


def _method(pointer, index, *types):
    table = C.cast(pointer, C.POINTER(C.POINTER(C.c_void_p)))[0]
    function = C.WINFUNCTYPE(C.c_int32, C.c_void_p, *types)(table[index])
    return lambda *args: function(pointer, *args)


def _release(pointer):
    if pointer:
        _method(pointer, 2)()


class _Handler:
    """The one COM object Windows needs from us: told when activation is done."""

    def __init__(self):
        self.done = threading.Event()
        known = {bytes(GUID.of(i).raw) for i in (IUNKNOWN, IAGILE, IHANDLER)}

        def query(this, iid, out):
            if C.string_at(iid, 16) in known:
                out[0] = this
                return 0
            out[0] = None
            return -2147467262  # E_NOINTERFACE

        def completed(this, operation):
            self.done.set()
            return 0

        P = C.c_void_p
        self._functions = [
            C.WINFUNCTYPE(C.c_int32, P, P, C.POINTER(P))(query),
            C.WINFUNCTYPE(C.c_uint32, P)(lambda this: 2),  # lifetime is held by _keep_alive
            C.WINFUNCTYPE(C.c_uint32, P)(lambda this: 1),
            C.WINFUNCTYPE(C.c_int32, P, P)(completed)]
        self._table = (P * 4)(*[C.cast(f, P).value for f in self._functions])
        self._object = (P * 1)(C.addressof(self._table))
        self.pointer = C.addressof(self._object)


_keep_alive = []  # Windows may still hold a handler after activation, so never free them


def _activate(pid):
    params = ActivationParams(1, pid, 0)  # process loopback, include the process tree
    variant = PropVariant(vt=65, size=C.sizeof(params), data=C.addressof(params))
    handler = _Handler()
    _keep_alive.append((handler, params, variant))
    activate = C.WinDLL("Mmdevapi").ActivateAudioInterfaceAsync
    activate.argtypes = [C.c_wchar_p, C.POINTER(GUID), C.POINTER(PropVariant), C.c_void_p, C.POINTER(C.c_void_p)]
    activate.restype = C.c_int32
    operation, client, result = C.c_void_p(), C.c_void_p(), C.c_int32()
    _check(activate("VAD\\Process_Loopback", C.byref(GUID.of(IAUDIOCLIENT)), C.byref(variant),
                    handler.pointer, C.byref(operation)), "Starting process capture")
    try:
        if not handler.done.wait(ACTIVATE_TIMEOUT):
            raise RuntimeError("Windows did not start process capture in time")
        _check(_method(operation, 3, C.POINTER(C.c_int32), C.POINTER(C.c_void_p))(C.byref(result), C.byref(client)),
               "Reading the capture result")
        _check(result.value, "Process capture (needs Windows 10 2004 or later)")
        return client
    finally:
        _release(operation)


def record(pid, seconds, path, started=None, cancelled=lambda: False):
    """Record `seconds` of one process to a 16-bit stereo WAV.

    `started` is called once capture is running, so playback can begin after it.
    """
    ole = C.WinDLL("ole32")
    initialised = ole.CoInitializeEx(None, 0) >= 0
    client = capture = None
    running = False
    try:
        client = _activate(pid)
        fmt = WaveFormat(1, CHANNELS, RATE, RATE * FRAME_BYTES, FRAME_BYTES, SAMPLE_BYTES * 8, 0)
        # Loopback, with Windows converting to our format. 200 ms buffer.
        _check(_method(client, 3, C.c_int32, C.c_uint32, C.c_int64, C.c_int64, C.c_void_p, C.c_void_p)(
            0, 0x00020000 | 0x80000000 | 0x08000000, 2000000, 0, C.addressof(fmt), None), "Setting up capture")
        capture = C.c_void_p()
        _check(_method(client, 14, C.POINTER(GUID), C.POINTER(C.c_void_p))(
            C.byref(GUID.of(ICAPTURE)), C.byref(capture)), "Opening the capture stream")
        get_buffer = _method(capture, 3, C.POINTER(C.c_void_p), C.POINTER(C.c_uint32), C.POINTER(C.c_uint32), C.c_void_p, C.c_void_p)
        release_buffer = _method(capture, 4, C.c_uint32)
        next_packet = _method(capture, 5, C.POINTER(C.c_uint32))
        _check(_method(client, 10)(), "Starting capture")
        running = True
        if started:
            started()
        wanted = int(seconds * RATE) * FRAME_BYTES
        audio = bytearray()
        deadline = time.monotonic() + seconds + 1.0
        while len(audio) < wanted and time.monotonic() < deadline:
            if cancelled():
                raise RuntimeError("Listening was cancelled")
            waiting = C.c_uint32()
            _check(next_packet(C.byref(waiting)), "Capture")
            if not waiting.value:
                time.sleep(0.01)
                continue
            data, frames, flags = C.c_void_p(), C.c_uint32(), C.c_uint32()
            _check(get_buffer(C.byref(data), C.byref(frames), C.byref(flags), None, None), "Capture")
            size = frames.value * FRAME_BYTES
            audio += bytes(size) if flags.value & 2 else C.string_at(data, size)  # 2 = silent
            _check(release_buffer(frames.value), "Capture")
        heard = len(audio) // FRAME_BYTES / RATE
        # Windows may send nothing at all while the program is silent.
        audio += bytes(max(0, wanted - len(audio)))
        with wave.open(path, "wb") as out:
            out.setnchannels(CHANNELS)
            out.setsampwidth(SAMPLE_BYTES)
            out.setframerate(RATE)
            out.writeframes(bytes(audio[:wanted]))
        return {"path": path, "seconds": seconds, "seconds_received": round(min(heard, seconds), 2)}
    finally:
        if running:
            _method(client, 11)()
        _release(capture)
        _release(client)
        if initialised:
            ole.CoUninitialize()


if __name__ == "__main__":
    import array
    length = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
    target = sys.argv[2] if len(sys.argv) > 2 else "ableton_listen.wav"
    report = record(find_ableton(), length, target)
    with wave.open(target) as f:
        samples = array.array("h", f.readframes(f.getnframes()))
    report["peak"] = round(max(map(abs, samples), default=0) / 32768, 4)
    print(report)
