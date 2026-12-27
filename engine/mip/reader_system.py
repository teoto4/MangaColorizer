"""Worker-only Windows OCR and one-core CPU limits. No shell or installer."""

import ctypes as C
from contextlib import ExitStack
import math
import os
import time
from uuid import UUID

MIN_FREE_KIB = 5_500_000
MAX_PIXELS = 3_900_000


class Deferred(RuntimeError):
    """Retry later, never treat resource pressure as evidence of absent text."""


class _Status(C.Structure):
    _fields_ = [("size", C.c_uint32), ("load", C.c_uint32)] + [
        (field, C.c_uint64)
        for field in (
            "physical",
            "physical_free",
            "commit",
            "commit_free",
            "virtual",
            "virtual_free",
            "extended",
        )
    ]


class _Counters(C.Structure):
    _fields_ = [("size", C.c_uint32), ("faults", C.c_uint32)] + [
        (field, C.c_size_t)
        for field in (
            "peak_ws",
            "ws",
            "peak_paged",
            "paged",
            "peak_npag",
            "npag",
            "commit",
            "peak_commit",
            "private",
        )
    ]


def _snapshot():
    k = C.WinDLL("kernel32", use_last_error=True, winmode=0x800)
    s = _Status(C.sizeof(_Status))
    p = _Counters(C.sizeof(_Counters))
    if not (
        k.GlobalMemoryStatusEx(C.byref(s))
        and k.K32GetProcessMemoryInfo(C.c_void_p(-1), C.byref(p), p.size)
    ):
        raise Deferred("Could not verify available memory")
    return dict(
        available_commit_kib=s.commit_free // 1024,
        peak_ws_kib=p.peak_ws // 1024,
        peak_commit_kib=p.peak_commit // 1024,
    )


def check():
    snap = _snapshot()
    if snap["available_commit_kib"] <= MIN_FREE_KIB:
        raise Deferred("Low available virtual memory")
    if max(snap["peak_ws_kib"], snap["peak_commit_kib"]) >= 215 * 1024:
        raise Deferred("OCR process reached its soft memory limit")
    return snap


def prepare():
    """Only for an isolated worker process. Set no machine-wide options."""
    if os.name != "nt":
        raise Deferred("Windows resource probe unavailable")
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "OPENCV_FOR_THREADS_NUM",
    ):
        os.environ[key] = "1"
    os.environ.update(OPENCV_OPENCL_RUNTIME="disabled", CUDA_VISIBLE_DEVICES="-1")
    k = C.WinDLL("kernel32", use_last_error=True, winmode=0x800)
    proc = C.c_void_p(-1)
    mask = C.c_size_t()
    system_mask = C.c_size_t()
    if not k.GetProcessAffinityMask(proc, C.byref(mask), C.byref(system_mask)):
        raise Deferred("Cannot read worker CPU affinity")
    one = mask.value & -mask.value
    if not one or not k.SetProcessAffinityMask(proc, C.c_size_t(one)):
        raise Deferred("Cannot set worker CPU affinity")
    check()
    return dict(cpu_mask=one, **check())


class LanguageUnavailable(Exception):
    """No local Russian OCR resource."""


P, U, Int32 = C.c_void_p, C.c_uint32, C.c_int32
# Public WinRT interface order and GUIDs follow Microsoft's windows-rs projections.
RT = C.WinDLL("combase", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
RT.WindowsGetStringRawBuffer.restype = P
RT.RoUninitialize.restype = None


def _ok(hr):
    if hr < 0:
        raise OSError("WinRT HRESULT 0x%08X" % (hr & 0xFFFFFFFF))


def _id(value):
    return (C.c_ubyte * 16).from_buffer_copy(UUID(value).bytes_le)


def _call(obj, slot, *args, out=P):
    if not obj:
        raise OSError("Missing WinRT object")
    vtable = C.cast(obj, C.POINTER(C.POINTER(P)))[0]
    if out is not None:
        result = out()
        args += (C.pointer(result),)
    method = C.WINFUNCTYPE(Int32, P, *(type(arg) for arg in args))(vtable[slot])
    hr = method(obj, *args)
    if slot != 2:
        _ok(hr)
    if out is not None:
        return result


def _text(obj, slot):
    string = _call(obj, slot)
    if not string:
        return ""
    try:
        n = U()
        raw = RT.WindowsGetStringRawBuffer(string, C.byref(n))
        return C.wstring_at(raw, n.value)
    finally:
        RT.WindowsDeleteString(string)


def _union(boxes):
    return [fn(col) for fn, col in zip((min, min, max, max), zip(*boxes))]


def _rotate(rect, angle, width, height):
    x, y, w, h = rect
    rad = math.radians(angle or 0)
    co, si = math.cos(rad), math.sin(rad)
    cx, cy = width / 2, height / 2
    xs, ys = zip(
        *[
            (cx + (a - cx) * co - (b - cy) * si, cy + (a - cx) * si + (b - cy) * co)
            for a in (x, x + w)
            for b in (y, y + h)
        ]
    )
    return [
        max(0, math.floor(min(xs))),
        max(0, math.floor(min(ys))),
        min(width, math.ceil(max(xs))),
        min(height, math.ceil(max(ys))),
    ]


def recognize(gray, lang="ru", timeout=12.0):
    """Return original-page XYXY word/line bounds. WinRT has no confidence."""
    check()
    height, width = gray.shape
    if not (
        gray.flags.c_contiguous and gray.dtype.name == "uint8" and 0 < width * height <= MAX_PIXELS
    ):
        raise ValueError("Expected bounded contiguous 8-bit grayscale")
    with ExitStack() as stack:
        _ok(RT.RoInitialize(U(1)))
        stack.callback(RT.RoUninitialize)

        def own(obj):
            if obj:
                stack.callback(_call, obj, 2, out=None)
            return obj

        def factory(name, iid):
            hs, obj = P(), P()
            _ok(RT.WindowsCreateString(C.c_wchar_p(name), U(len(name)), C.byref(hs)))
            try:
                _ok(RT.RoGetActivationFactory(hs, C.byref(_id(iid)), C.byref(obj)))
                return own(obj)
            finally:
                RT.WindowsDeleteString(hs)

        def refs(vector):
            for i in range(_call(vector, 7, out=U).value):
                yield own(_call(vector, 6, U(i)))

        ocr = factory("Windows.Media.Ocr.OcrEngine", "5bffa85a-3384-3540-9940-699120d428a8")
        if max(width, height) > _call(ocr, 6, out=U).value:
            raise ValueError("Input exceeds Windows OCR limit")
        languages = own(_call(ocr, 7))
        language = next(
            (v for v in refs(languages) if _text(v, 6).lower().split("-")[0] == lang), None
        )
        if not language:
            raise LanguageUnavailable
        engine = own(_call(ocr, 9, language))
        buffers = factory("Windows.Storage.Streams.Buffer", "71af914d-c10f-484b-bc50-14bc623b3a27")
        bitmaps = factory(
            "Windows.Graphics.Imaging.SoftwareBitmap", "df0385db-672f-4a9d-806e-c2442f343e86"
        )
        n = width * height
        buf = own(_call(buffers, 6, U(n)))
        _call(buf, 8, U(n), out=None)
        addressable = own(_call(buf, 0, C.pointer(_id("905a0fef-bc53-11df-8c49-001e4fc686da"))))
        data = _call(addressable, 3)
        if not data or _call(buf, 7, out=U).value != n:
            raise OSError("Invalid WinRT buffer")
        C.memmove(data, gray.ctypes.data, n)
        bitmap = own(_call(bitmaps, 9, buf, Int32(62), Int32(width), Int32(height)))  # Gray8
        check()
        op = own(_call(engine, 6, bitmap))
        info = own(_call(op, 0, C.pointer(_id("00000036-0000-0000-c000-000000000046"))))
        deadline = time.monotonic() + timeout
        try:
            while _call(info, 7, out=Int32).value == 0:
                if time.monotonic() > deadline:
                    raise TimeoutError("Windows OCR timeout")
                check()
                time.sleep(0.015)
        except Exception:
            _call(info, 9, out=None)
            raise
        result = own(_call(op, 8))
        angle_ref = own(_call(result, 7))
        degrees = _call(angle_ref, 6, out=C.c_double).value if angle_ref else None
        lines = []
        seen = 0
        for line in refs(own(_call(result, 6))):
            words = []
            for word in refs(own(_call(line, 6))):
                seen += 1
                if seen > 2048:
                    raise Deferred("Too many native words")
                box = _rotate(_call(word, 6, out=C.c_float * 4), degrees, width, height)
                if box[2] > box[0] and box[3] > box[1]:
                    words.append(dict(text=_text(word, 7), box=box))
            if words:
                lines.append(
                    dict(
                        box=_union(w["box"] for w in words),
                        text=_text(line, 7),
                        words=words,
                        confidence=None,
                    )
                )
        return dict(lines=lines, clockwise_degrees=degrees, language=_text(language, 6))
