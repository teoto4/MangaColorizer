"""Optional MOSS+ proof. Local panel detection may veto background changes."""

from hashlib import sha256
import time
import cv2
import numpy as np
from . import moss_second, moss_light as ml, press_garment, press_material, press_spatial
from . import press_islands, press_tint, press_relief_guard as guard, press_exposure
from . import press_pigment as pg, press_atmosphere, panel_evidence
from . import press_glaze, press_streak, press_panel_link, press_limbs
from . import press_stream_rims, press_stream_film, press_stream_sam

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


def _validate(validate, trial, previous):
    verified = validate(trial)
    if len(verified) != len(previous) or not all(
        current["passed"]
        and current["panel"] == earlier["panel"]
        and current["retained"] >= earlier["retained"]
        for current, earlier in zip(verified, previous)
    ):
        raise ValueError("Ослаблены штрихи ранее принятой версии")
    return verified


class Atelier(press_material.Material):
    version = VERSION
    modules = press_material.Material.modules + (
        press_islands,
        press_tint,
        press_exposure,
        press_exposure.press_inlay,
        guard,
        guard.registration,
        guard.taper,
        press_atmosphere,
        panel_evidence,
        panel_evidence.scene,
        press_glaze,
        press_streak,
        press_panel_link,
        press_stream_film,
        press_stream_rims,
        press_stream_sam,
        press_limbs,
        press_limbs.segments,
        press_limbs.trace,
        press_limbs.cuffs,
    )

    def __init__(self, root, skin, *, state=None, panels, checks, auxiliary=None):
        super().__init__(root, skin, state=state)
        self.panels = panels
        self.checks = checks
        self.auxiliary = auxiliary
        self.reading = None

    def _materials(self, page, base, old, held, draft, previous, validate, stop):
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
        guard.taper.check(page.g, old, trial)
        verified = _validate(validate, trial, previous)
        report.update(
            changed_y=int((ml.luma(old) != ml.luma(trial)).sum()),
            accepted_rgb=sha256(np.ascontiguousarray(trial)).hexdigest(),
        )
        return trial, verified, report

    def _limbs(self, page, base, old, held, material, earlier, checked, validate, stop):
        """One provisional replacement in the same print, before background or film.

        Preserve the preceding proof byte-for-byte on any uncertainty. The
        material and the alternative have a common reference on the input
        side. Nothing changes outside the selected visible surfaces.
        """
        extra = handoff(page.reports, self.auxiliary)
        if extra is not None:
            extra = _grid(extra, page.g)
        prior = material.view()
        prior.setflags(write=False)
        trial, note = press_limbs.propose(
            self.root, page, old, prior, base, held, self.skin, extra, stop
        )
        pg._poll(stop)
        if trial is prior and not note["changed"]:
            return material, checked, note
        change = _check(page, base, old, held, trial)
        delta = np.any(material != trial, 2)
        if (
            note["status"] != "proposal"
            or int(delta.sum()) != note["changed"]
            or np.any(delta & (held | page.lock))
        ):
            raise ValueError("Несовместимый отчёт о границах тела")
        guard.taper.check(page.g, old, trial)
        accepted, proof = guard.proof(
            page, old, trial, base, self.panels, self.checks, earlier, stop
        )
        if not np.array_equal(accepted, trial):
            return (
                material,
                checked,
                dict(
                    note,
                    status="abstained",
                    reason="panel-budget",
                    changed=0,
                    budgets=proof["budgets"],
                ),
            )
        verified = _validate(validate, trial, checked)
        note.update(
            status="hypothesis",
            material_before=sha256(np.ascontiguousarray(material)).hexdigest(),
            material_after=sha256(np.ascontiguousarray(trial)).hexdigest(),
            changed_y=int((ml.luma(material) != ml.luma(trial)).sum()),
            overlap=int((delta & np.any(material != old, 2)).sum()),
            cumulative=int(change.sum()),
        )
        return trial, verified, note

    def _background(self, page, base, original, held, material, previous, validate, stop):
        """One disjoint exposure on unassigned scenery. A failure keeps the garment pass."""
        pg._poll(stop)
        if press_spatial._free() < 1024**3 + 320 * page.g.size:
            return material, previous, dict(status="insufficient-memory", changed=0)
        # Keep a one-pixel gap around the accepted material. A plateau
        # edge split across passes must still satisfy the joint gradient.
        used = np.uint8(np.any(original != material, 2))
        keep = held | (cv2.dilate(used, np.ones((3, 3), "u1")) > 0) | page.lock
        keep.setflags(write=False)
        frozen = material.view()
        frozen.setflags(write=False)
        proposal, note = press_atmosphere.propose(self.root, page, frozen, keep, self.skin, stop)
        _rgb(proposal, page.g.shape)
        change = np.any(proposal != material, 2)
        note.update(changed=0, proposed=int(change.sum()))
        if not note["proposed"]:
            if note["status"] == "proposal":
                note["status"] = "abstained"
            return material, previous, note
        if note["status"] != "proposal" or np.any(change & keep):
            raise ValueError("Фон вышел за пределы свободного участка")
        known = (page.mat != 0) | (page.prior != 0) | (page.claims != 0) | (page.owners != 0)
        if np.any(change & (known | (self.skin > -0.115))):
            raise ValueError("Фон пересёк распознанный предмет или фигуру")
        adjusted, guard_log = guard.project(page, material, proposal, base, ~change, stop)
        trial, examination = guard.proof(
            page, material, adjusted, base, self.panels, self.checks, previous, stop
        )
        mask = _check(page, base, material, keep, trial)
        if np.any(mask & ~change):
            raise ValueError("Тень вышла за границы предложения")
        note.update(examination, guard=guard_log, changed=int(mask.sum()))
        if not note["changed"]:
            note.update(status="abstained")
            return material, previous, note
        pg._poll(stop)
        union = _check(page, base, original, held, trial)
        if not np.array_equal(union, mask | (used != 0)):
            raise ValueError("При сборке фона изменился материал")
        guard.taper.check(page.g, original, trial)
        checked = _validate(validate, trial, previous)
        note.update(status="hypothesis", changed_y=int((ml.luma(material) != ml.luma(trial)).sum()))
        return trial, checked, note

    def _expose(self, page, base, old, held, draft, previous, validate, stop):
        result, checked, report = self._materials(
            page, base, old, held, draft, previous, validate, stop
        )
        if report["status"] not in ("hypothesis", "abstained", "no-evidence"):
            return result, checked, report
        start = time.monotonic()
        try:
            candidate, tests, evidence = self._limbs(
                page, base, old, held, result, previous, checked, validate, stop
            )
            if evidence["changed"]:
                report.update(
                    status="hypothesis",
                    changed=evidence["cumulative"],
                    accepted_rgb=evidence["material_after"],
                    changed_y=int((ml.luma(old) != ml.luma(candidate)).sum()),
                )
                result, checked = candidate, tests
        except InterruptedError:
            raise
        except Exception as exc:
            evidence = dict(status="declined", reason=str(exc) or type(exc).__name__, changed=0)
        report["continuity"] = dict(evidence, seconds=round(time.monotonic() - start, 3))
        report.update(revision=press_exposure.REVISION, material_changed=report["changed"])
        start = time.monotonic()
        try:
            candidate, tests, evidence = self._background(
                page, base, old, held, result, checked, validate, stop
            )
            if evidence["changed"]:
                # Report the union relative to the original 1.8 print.
                report.update(
                    status="hypothesis",
                    material_rgb=report.get("accepted_rgb", report["previous_rgb"]),
                    accepted_rgb=sha256(np.ascontiguousarray(candidate)).hexdigest(),
                    changed=report["changed"] + evidence["changed"],
                    changed_y=int((ml.luma(old) != ml.luma(candidate)).sum()),
                )
                result, checked = candidate, tests
        except InterruptedError:
            raise
        except Exception as exc:
            evidence = dict(status="declined", reason=str(exc) or type(exc).__name__, changed=0)
        evidence.update(
            version=press_atmosphere.VERSION, seconds=round(time.monotonic() - start, 3)
        )
        report["background"] = evidence
        report["proposed"] = report.get("proposed", 0) + evidence.get("proposed", 0)
        return result, checked, report

    def _film(self, page, base, old, held, material, draft, previous, validate, stop):
        """Keep all earlier accepted changes, including lettering and exposure."""
        pg._poll(stop)
        if draft is None or self.skin is None:
            return material, previous, dict(status="unavailable", changed=0)
        keep = held | np.any(old != material, axis=2) | page.lock
        original = material.view()
        original.setflags(write=False)
        trial, note = press_glaze.proposal(
            self.root,
            page,
            original,
            base,
            keep,
            self.skin,
            _grid(draft, page.g),
            self.reading,
            stop,
        )
        pg._poll(stop)
        if trial is original and not note["changed"]:
            return material, previous, note
        mask = _check(page, base, material, keep, trial)
        if (
            note["status"] != "hypothesis"
            or note["changed"] != int(mask.sum())
            or not np.array_equal(ml.luma(material), ml.luma(trial))
        ):
            raise ValueError("Нарушена граница цветной плёнки")
        _check(page, base, old, held, trial)
        guard.taper.check(page.g, material, trial)
        guard.taper.check(page.g, old, trial)
        verified = _validate(validate, trial, previous)
        return trial, verified, note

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
        if (
            self.reading
            and self.reading.get("signals")
            and report["status"] in ("hypothesis", "no-evidence", "abstained")
        ):
            start = time.monotonic()
            try:
                result, checked, glaze = self._film(
                    page, base, old, held, result, draft, checked, validate, stop
                )
            except InterruptedError:
                raise
            except Exception as exc:
                glaze = dict(status="declined", reason=type(exc).__name__, changed=0)
            log["glaze"] = dict(glaze, seconds=round(time.monotonic() - start, 3))
        return result, checked, log
