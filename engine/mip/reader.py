"""Read-only, offline Russian text evidence from an original and its verified panel geometry."""

from hashlib import sha256
import math
import time

from . import reader_assets as files, reader_evidence as evidence, reader_process as process
from .reader_assets import Refused, need, poll

VERSION = "reader-ru/2"


def observe(source, expected_sha256, layout, *, stop=None, timeout=30):
    """Return redacted mentions. A failed or empty result never proves text is absent.

    source is absolute under the installation's input directory, or relative to it.
    expected_sha256 is the job's digest of the original file, not a decoded image.
    layout is scene-layout-1 or page-understanding-v1 for that same original.
    The host owns the stop callback. Nothing is cached or written by this call.
    """
    base = dict(
        version=VERSION,
        status="invalid",
        reason="invalid_input",
        groups=[],
        signals=[],
        completeness="unknown",
        review_required=True,
        allow_automatic_action=False,
    )
    phase = "invalid_input"
    try:
        need(
            type(timeout) in (float, int) and 0 < timeout <= 120 and math.isfinite(timeout),
            "bad_timeout",
        )
        need(stop is None or callable(stop), "invalid_callback")
        deadline = time.monotonic() + timeout
        poll(stop, deadline)
        phase = "unsupported_image"
        path, image, size = files.snapshot(source, expected_sha256)
        poll(stop, deadline)
        phase = "invalid_geometry"
        geometry = evidence.geometry(layout, expected_sha256, size)
        poll(stop, deadline)
        phase = "worker_failed"
        raw = process.run(image, stop, deadline)
        poll(stop, deadline)
        phase = "invalid_response"
        result = evidence._review(raw, geometry)
        poll(stop, deadline)
        phase = "source_changed"
        current = files.local(files.ROOT / "input", path)
        need(
            sha256(files.bounded(current, files.LIMIT)).hexdigest() == expected_sha256,
            "source_changed",
        )
        poll(stop, deadline)
        base.update(result, worker_sha256=process.WORKER_SHA)
    except Refused as exc:
        base.update(status=exc.args[0], reason=exc.args[1])
    except InterruptedError:
        base.update(status="cancelled", reason="stop_requested")
    except MemoryError:
        base.update(status="deferred", reason="resource_limit")
    except (OSError, ImportError):
        base.update(status="unavailable", reason="local_resource")
    except Exception:
        base.update(reason=phase)
    return base
