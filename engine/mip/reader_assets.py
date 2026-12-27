"""Read bounded snapshots on local disks. No model or image path enters the worker."""

import ctypes
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import re
import stat
import time

MODEL = "PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx"
REVISION = "9a32171fc5718746875e1a261818884517975013"
WEIGHTS = "b3018ef2b09a0250b6e0c8e871c927098363e5fd4df890cc68e8358eb0aaf1bd"
ALPHABET = "025039bac23eb4a308efcefa4d58eab3af440767815c6ba6938468bf6353ee5a"
MANIFEST = "ca252a8c1cb082327d114cef27bfd98155a220dc563d9a6925123479736bf9b1"
ROOT = Path(__file__).absolute().parents[2]
LIMIT = 16_000_000


class Refused(Exception):
    """Only fixed status and reason codes can leave this package."""


def need(condition, reason, status="invalid"):
    if not condition:
        raise Refused(status, reason)


def poll(stop, deadline):
    if stop is not None and stop():
        raise Refused("cancelled", "stop_requested")
    need(time.monotonic() < deadline, "timeout", "deferred")


def _ordinary(path, folder):
    meta = path.lstat()
    need(not getattr(meta, "st_file_attributes", 0) & 0x400, "redirect")  # reparse point
    if folder:
        need(stat.S_ISDIR(meta.st_mode), "not_directory")
    else:
        need(stat.S_ISREG(meta.st_mode) and meta.st_nlink == 1, "not_single_file")
    return meta


def local(base, path, *, folder=False):
    """Check all ancestors, including the installation root. Never resolve a redirect."""
    need(isinstance(path, (str, Path)), "bad_path")
    name = Path(path)
    need(
        not str(path).startswith(("\\\\", "//"))
        and not name.drive.startswith("\\\\")
        and not (name.anchor and not name.is_absolute()),
        "nonlocal",
    )
    target = base / name
    need(target.is_absolute() and target.is_relative_to(base) and target != base, "outside_project")
    parts = target.parts[1:]
    need(
        all(
            part != ".."
            and ":" not in part
            and not part.endswith((".", " "))
            and not Path(part).is_reserved()
            and not any(ord(ch) < 32 for ch in part)
            for part in parts
        ),
        "bad_path",
    )
    if os.name == "nt":
        need(bool(re.fullmatch(r"[A-Za-z]:", target.drive)), "nonlocal")
        drive_type = ctypes.WinDLL("kernel32", winmode=0x800).GetDriveTypeW
        need(drive_type(ctypes.c_wchar_p(target.anchor)) in (2, 3), "nonlocal")
    current = Path(target.anchor)
    for position, part in enumerate(parts):
        current /= part
        _ordinary(current, folder or position < len(parts) - 1)
    return current


def bounded(path, limit):
    meta = _ordinary(path, False)
    need(0 < meta.st_size <= limit, "bad_size")
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        need(os.path.samestat(meta, opened) and opened.st_nlink == 1, "changed_file")
        data = stream.read(meta.st_size + 1)
        need(
            len(data) == meta.st_size and os.path.samestat(opened, _ordinary(path, False)),
            "changed_file",
        )
        return data


def pinned(path, limit, digest, *, source=False):
    data = bounded(path, limit)
    if source:  # Git may check out CRLF on Windows.
        data = data.replace(b"\r\n", b"\n")
    need(
        sha256(data).hexdigest() == digest,
        "code_digest" if source else "weights_digest",
        "unavailable",
    )
    return data


def assets():
    """Only the fixed pair of data files. No directory supplied by a caller."""
    try:
        manifest = bounded(local(ROOT, "Config/reader-weights.json"), 4096)
        need(
            sha256(manifest.replace(b"\r\n", b"\n")).hexdigest() == MANIFEST,
            "manifest_mismatch",
            "unavailable",
        )
        folder = local(ROOT, "models/reader", folder=True)
        expected = {"inference.onnx", "inference.yml"}
        found = set()
        for item in folder.iterdir():
            need(item.name in expected, "weights_contents", "unavailable")
            found.add(item.name)
        need(found == expected, "weights_unavailable", "unavailable")
        weights = pinned(local(folder, "inference.onnx"), 7_887_627, WEIGHTS)
        alphabet = pinned(local(folder, "inference.yml"), 4_538, ALPHABET)
        return weights, alphabet
    except OSError as exc:
        raise Refused("unavailable", "weights_unavailable") from exc


def snapshot(source, expected):
    from PIL import Image

    need(type(expected) is str and re.fullmatch("[a-f0-9]{64}", expected), "missing_source_hash")
    path = local(ROOT / "input", source)
    need(path.suffix.lower() in (".png", ".jpg", ".jpeg"), "unsupported_image")
    raw = bounded(path, LIMIT)
    need(sha256(raw).hexdigest() == expected, "source_mismatch")
    with Image.open(BytesIO(raw), formats=("JPEG", "PNG")) as image:
        need(
            image.width * image.height <= 3_900_000
            and max(image.size) <= 8192
            and getattr(image, "n_frames", 1) == 1,
            "unsupported_grid",
        )
        need(image.mode in ("1", "L", "LA", "P", "RGB", "RGBA"), "unsupported_format")
        image.load()
        orientation = image.getexif().get(274, 1)
        need(type(orientation) is int and orientation == 1, "exif_transform")
        if "A" in image.getbands() or "transparency" in image.info:
            need(
                image.convert("RGBA").getchannel("A").getextrema() == (255, 255),
                "transparent_pixels",
            )
        return path, raw, list(image.size)
