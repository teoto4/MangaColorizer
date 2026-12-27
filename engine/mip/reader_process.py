"""Host transport. Only the installed interpreter and pinned worker sources may execute."""

import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time

from . import reader_assets as files
from .reader_assets import Refused, local, need, pinned, poll

MAX_REPLY = 4_000_000
# Order is the worker's dependency order. A source change requires an explicit pin update.
SOURCES = (
    ("reader_system", "1c42a3eecc4409ca7038af5fa29f286a6eefb2ee423ef5f722ada30f354a4767"),
    ("reader_votes", "c5198ab0e65feb825f4867070760810c09634b5dd1adc39632b160eff1becdcc"),
    ("reader_ink", "d0af4d099b2d9e9bb82c8f401125e5d1bf5b0765ff645267b44bd0672dfd200f"),
    ("reader_recognizer", "fa67de72c337854763b1bc29fcfd362131d8cd616d52905866266855587c91c9"),
    ("reader_splice", "a3663ee3ef708bc0c2a068993c7aa035dff2791ff48a57801f1e5afbefaeb0ea"),
    ("reader_worker", "77909cc1d7edd922af46b7788bbe5141cbe50a3879db641c1e4db89edb9bce26"),
)
WORKER_SHA = sha256(json.dumps(SOURCES, separators=(",", ":")).encode()).hexdigest()

# Each Python source is checked twice. Never import from the input or model directory,
# never look up helper scripts or bytecode by name. Remaining blocks are data only.
_BOOT = r"""
import sys
from pathlib import Path
if not sys.flags.isolated or not sys.dont_write_bytecode or sys.version_info[:2] != (3, 12):
    raise SystemExit(2)
home = Path(sys.executable).parent
sys.path[:] = [str(home / 'python312.zip'), str(home), str(home / 'Lib/site-packages')]
from hashlib import sha256
import json, struct, types

def block(limit):
    n, = struct.unpack('<I', sys.stdin.buffer.read(4))
    if not 0 < n <= limit:
        raise SystemExit(3)
    data = sys.stdin.buffer.read(n)
    if len(data) != n:
        raise SystemExit(4)
    return data

pkg = types.ModuleType('_mip_reader')
pkg.__path__ = ()
sys.modules[pkg.__name__] = pkg
for name, digest in __SOURCE_PINS__:
    content = block(65536)
    if sha256(content).hexdigest() != digest:
        raise SystemExit(5)
    module = types.ModuleType(pkg.__name__ + '.' + name)
    module.__package__ = pkg.__name__
    sys.modules[module.__name__] = module
    setattr(pkg, name, module)
    exec(compile(content, '<' + name + '>', 'exec'), vars(module))
    if name == 'reader_system':
        try:
            module.prepare()
        except module.Deferred:
            sys.stdout.buffer.write(b'{"schema":"local-text/v1","status":"deferred","reason":"resource_limit"}')
            raise SystemExit(0)
result = pkg.reader_worker.process(block(16000000), block(7887627), block(4538))
reply = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()
if len(reply) > 4000000:
    raise SystemExit(6)
sys.stdout.buffer.write(reply)
""".replace("__SOURCE_PINS__", repr(SOURCES))


def program():
    directory = files.ROOT / "engine/mip"
    try:
        return [
            pinned(local(directory, name + ".py"), 65536, digest, source=True)
            for name, digest in SOURCES
        ]
    except OSError as exc:
        raise Refused("unavailable", "worker_missing") from exc


def _interpreter():
    need(os.name == "nt" and sys.version_info[:2] == (3, 12), "runtime_unavailable", "unavailable")
    exe = local(files.ROOT, "engine/python/python.exe")
    need(exe == Path(sys.executable).absolute(), "wrong_interpreter", "unavailable")
    return exe


def _environment(exe, kernel):
    buf = ctypes.create_unicode_buffer(32768)
    count = kernel.GetWindowsDirectoryW(buf, len(buf))
    need(0 < count < len(buf), "runtime_unavailable", "unavailable")
    system = Path(buf.value)
    return dict(
        SystemRoot=str(system),
        WINDIR=str(system),
        PATH=os.pathsep.join(map(str, (exe.parent, system / "System32"))),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        OPENCV_FOR_THREADS_NUM="1",
        OPENCV_OPENCL_RUNTIME="disabled",
        CUDA_VISIBLE_DEVICES="-1",
    )


def _attach(kernel, handle, child):
    return bool(kernel.AssignProcessToJobObject(handle, ctypes.c_void_p(int(child._handle))))


def _exchange(exe, chunks, stop, deadline):
    """Attach the idle worker before sending the first frame. Poll even during pipe writes."""
    poll(stop, deadline)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True, winmode=0x800)
    kernel.CreateJobObjectW.restype = ctypes.c_void_p
    ctypes.set_last_error(0)
    handle = ctypes.c_void_p(kernel.CreateJobObjectW(None, r"Local\MIP-Offline-Reader-RU"))
    need(handle, "worker_slot", "unavailable")
    try:
        need(ctypes.get_last_error() != 183, "busy", "deferred")
        args = [str(exe), "-I", "-B", "-X", "utf8", "-c", _BOOT]
        with subprocess.Popen(
            args,
            cwd=exe.parent,
            env=_environment(exe, kernel),
            creationflags=subprocess.CREATE_NO_WINDOW,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            shell=False,
        ) as child:
            received = []

            def transfer():
                try:
                    with child.stdin as stream:
                        for chunk in chunks:
                            stream.write(struct.pack("<I", len(chunk)))
                            stream.write(chunk)
                except (OSError, ValueError):
                    # An early resource veto can close stdin before any pixels are read.
                    pass
                try:
                    received.append(child.stdout.read(MAX_REPLY + 1))
                except (OSError, ValueError):
                    pass

            thread = threading.Thread(target=transfer, daemon=True)
            attached = False
            try:
                attached = _attach(kernel, handle, child)
                need(attached, "worker_isolation", "unavailable")
                poll(stop, deadline)
                thread.start()
                while child.poll() is None:
                    poll(stop, deadline)
                    try:
                        child.wait(timeout=min(0.05, max(0.0, deadline - time.monotonic())))
                    except subprocess.TimeoutExpired:
                        pass
                thread.join(1)
                poll(stop, deadline)
                need(
                    child.returncode == 0 and received and 0 < len(received[0]) <= MAX_REPLY,
                    "worker_failed",
                    "unavailable",
                )
                return received[0]
            finally:
                if child.poll() is None:
                    # If attachment failed, terminating an empty job can still return success.
                    if attached:
                        kernel.TerminateJobObject(handle, 1)
                    if child.poll() is None:
                        child.kill()
                    child.wait()
                if thread.is_alive():
                    thread.join(1)
    finally:
        kernel.CloseHandle(handle)


def run(raw, stop, deadline):
    poll(stop, deadline)
    weights, alphabet = files.assets()
    poll(stop, deadline)
    return _exchange(_interpreter(), [*program(), raw, weights, alphabet], stop, deadline)
