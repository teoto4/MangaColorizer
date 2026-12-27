"""Private, fail-closed handoff from the original scan to the optional light proof."""

from hashlib import sha256
from pathlib import Path
import time

from . import reader, reader_assets, reader_evidence, reader_process, reader_ru, reader_votes

VERSION = "panel-reading-1"


def detached(status, reason):
    return dict(
        handoff=VERSION,
        status=status,
        reason=reason,
        signals=[],
        allow_automatic_action=False,
    )


def _code():
    host = [reader, reader_assets, reader_evidence, reader_process, reader_ru, reader_votes]
    return {
        module.__name__.split(".")[-1]: sha256(
            Path(module.__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for module in host
    }


def observe(root, page, job, stop):
    """Produce only ephemeral observations. No transfer to personal or chapter memory."""
    start = time.monotonic()
    cfg = job.get("config", {})
    if cfg.get("personal_guidance") is not False or cfg.get("light_proof") is not True:
        return detached("disabled", "mode")
    if Path(root).absolute() != reader_assets.ROOT:
        return detached("unavailable", "installation")
    if not (reader_assets.ROOT / "models" / "reader").is_dir():
        return detached("not-installed", "local_package")
    key = job.get("source_hash")
    if not key or page.reports.get("source") != key or page.layout.get("source") != key:
        return detached("invalid", "mismatched_scan")
    if not job.get("source"):
        return detached("unavailable", "missing_original")
    if stop():
        raise InterruptedError
    report = reader.observe(job["source"], key, page.layout, stop=stop, timeout=24)
    if stop() or report.get("status") == "cancelled":
        raise InterruptedError
    if report["status"] == "ok":
        size = list(page.g.shape[::-1])
        if report.get("size") != size:
            return detached("invalid", "grid_size")
        grid = reader_evidence.geometry(page.layout, key, size)
        if (
            report.get("source_sha256") != key
            or report.get("geometry_sha256") != reader_evidence._fingerprint(grid)
            or report.get("worker_sha256") != reader_process.WORKER_SHA
            or report.get("version") != reader.VERSION
            or report.get("allow_automatic_action") is not False
            or any(
                s.get("status") != "hypothesis"
                or s.get("source_sha256") != key
                or s.get("allow_automatic_action") is not False
                or s.get("region") is not None
                for s in report["signals"]
            )
        ):
            return detached("invalid", "unbound_observation")
        # No raw OCR, no paths and no unrelated line locations in a run log.
        report = dict(report)
        for key in ("groups", "unread_proposals", "unmatched_windows_words"):
            report[key] = len(report[key])
        report["code"] = _code()
        report["code"]["press_dialogue"] = sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
    else:
        report = detached(report["status"], report.get("reason", "incomplete"))
    return dict(report, handoff=VERSION, seconds=round(time.monotonic() - start, 3))
