"""Optional MOSS+ exposure and pigment proof. No planner, model or disk access."""

from hashlib import sha256
import time
import cv2
import numpy as np
from . import moss_second, moss_light as ml, press_garment, press_material, press_spatial
from . import press_islands, press_tint, press_relief_guard as guard, press_exposure
from . import press_pigment as pg

VERSION = "moss-plus-1.9"


def handoff(reports, auxiliary):
    """The secondary observation must come from this precise invocation.

    A disagreeing, already applied, skipped or unverified control cannot
    corroborate a pigment. Never request another diffusion for this layer.
    """
    if auxiliary is None:
        return None
    secondary, match = auxiliary
    second = reports.get("second") or {}
    model = reports.get("model") or {}
    evidence = reports.get("consensus") or {}
    if (
        second.get("status") != "abstained"
        or second.get("version") != moss_second.VERSION
        or second.get("adapter") != moss_second.ADAPTER
        or second.get("transfer", {}).get("changed") != 0
        or type(match) is not float
        or not 0.9 <= match <= 1.0
        or round(match, 5) != second.get("aligned")
        or model.get("status") != "hypothesis"
        or not model.get("revision")
        or not model.get("scan")
        or second.get("source") != model["scan"]
        or not second.get("secondary")
        or evidence.get("status") not in ("no-conflict", "abstained", "applied")
        or evidence.get("first") != model.get("report")
        or evidence.get("source") != model["scan"]
        or evidence.get("secondary") != second["secondary"]
        or evidence.get("revision") != model["revision"]
    ):
        return None
    return secondary


def _rgb(value, shape):
    if not isinstance(value, np.ndarray) or value.shape != shape + (3,) or value.dtype != np.uint8:
        raise ValueError("Несовместимый цветной слой")


def _grid(rgb, g):
    if rgb.shape[:2] == g.shape:
        return rgb
    return cv2.resize(rgb, g.shape[::-1], interpolation=cv2.INTER_CUBIC)


def _check(page, base, old, held, trial):
    _rgb(trial, page.g.shape)
    mask = np.any(trial != old, axis=2)
    if np.any(held & mask) or np.any(page.lock & mask):
        raise ValueError("Затронута ранее проверенная деталь")
    if pg._seams(page.g, base, trial).any() or pg._seams(page.g, old, trial).any():
        raise ValueError("Лишняя граница после проверки света")
    return mask


class Atelier(press_material.Material):
    version = VERSION
    modules = press_material.Material.modules + (
        press_islands,
        press_tint,
        press_exposure,
        press_exposure.press_inlay,
        guard,
        guard.registration,
    )

    def __init__(self, root, skin, *, state=None, panels, checks, auxiliary=None):
        super().__init__(root, skin, state=state)
        self.panels = panels
        self.checks = checks
        self.auxiliary = auxiliary

    def _expose(self, page, base, old, held, draft, previous, validate, stop):
        g = page.g

        def skip(status):
            return old, previous, dict(status=status, changed=0)

        if draft is None or self.skin is None or page.unaltered is None:
            return skip("unavailable")
        if min(g.shape) < 32 or g.size > 6500000:
            return skip("budget")
        if press_spatial._free() < 1024**3 + 320 * g.size:
            return skip("insufficient-memory")
        field = self.skin
        if field.dtype != np.float32 or field.shape != g.shape or not np.isfinite(field).all():
            raise ValueError("Несовместимая карта кожи")
        if draft.ndim != 3 or min(draft.shape[:2]) < 1 or draft.shape[0] * draft.shape[1] > 6500000:
            raise ValueError("Несовместимый черновик")
        _rgb(draft, draft.shape[:2])
        for layer in (page.precise, page.unaltered, old, base):
            _rgb(layer, g.shape)
        aligned = _grid(draft, g)
        press_garment._validate(page, aligned, held)
        extra = handoff(page.reports, self.auxiliary)
        if extra is not None:
            _rgb(extra, draft.shape[:2])
            extra = _grid(extra, g)
        pg._poll(stop)
        old = old.view()
        old.setflags(write=False)
        held.setflags(write=False)
        proposed, report = press_exposure.paint(page, old, held, base, aligned, extra, field, stop)
        report.update(
            auxiliary=extra is not None, previous_rgb=sha256(np.ascontiguousarray(old)).hexdigest()
        )
        if proposed is old and not report["changed"]:
            return old, previous, report
        mask = _check(page, base, old, held, proposed)
        if int(mask.sum()) != report["changed"]:
            raise ValueError("Неверное число изменённых точек")
        trial, examination = guard.proof(
            page, old, proposed, base, self.panels, self.checks, previous, stop
        )
        after = mask if trial is proposed else _check(page, base, old, held, trial)
        if np.any(after & ~mask):
            raise ValueError("Вышли за пределы предложения")
        report.update(examination, proposed=report["changed"], changed=int(after.sum()))
        if not report["changed"]:
            report["status"] = "abstained"
            return old, previous, report
        pg._poll(stop)
        verified = validate(trial)
        if len(verified) != len(previous) or not all(
            current["passed"]
            and current["panel"] == earlier["panel"]
            and current["retained"] >= earlier["retained"]
            for current, earlier in zip(verified, previous)
        ):
            raise ValueError("Ослаблены штрихи ранее принятой версии")
        report.update(
            changed_y=int((ml.luma(old) != ml.luma(trial)).sum()),
            accepted_rgb=sha256(np.ascontiguousarray(trial)).hexdigest(),
        )
        return trial, verified, report

    def details(self, page, base, image, pairs, occupied, draft, previous, validate, stop):
        old, earlier, log = super().details(
            page, base, image, pairs, occupied, draft, previous, validate, stop
        )
        pg._poll(stop)
        start = time.monotonic()
        try:
            held = occupied | np.any(old != image, axis=2)
            result, checked, report = self._expose(
                page, base, old, held, draft, earlier, validate, stop
            )
        except InterruptedError:
            raise
        except Exception as exc:
            result, checked = old, earlier
            report = dict(status="declined", reason=str(exc) or type(exc).__name__, changed=0)
        report["seconds"] = round(time.monotonic() - start, 3)
        log["exposure"] = report
        return result, checked, log
