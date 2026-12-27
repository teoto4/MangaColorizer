"""An opt-in print proof that keeps light, contours and chroma independent.

Never let a successful chroma proposal become evidence for the next one.
Only the detector's sites can request a local pose session. Optional failures
have a transaction boundary at the last verified RGB and panel report.
"""

import ctypes
import os
from pathlib import Path
import time

import numpy as np

from . import moss_light as ml, press_pigment, press_surface, press_eye_guarded
from . import press_open_hand, press_hand_pose, press_hand_contour, press_pose_views, press_paper
from .runtime import local

VERSION = 'moss-plus-1.7'
MODEL = Path('models/pose/rtmw-x.onnx')


def _free():
    """Bytes of physical and commit headroom. Unknown capacity means abstain."""
    if os.name == 'nt':

        class Status(ctypes.Structure):
            _fields_ = [('size', ctypes.c_uint32), ('load', ctypes.c_uint32)] + [
                (key, ctypes.c_ulonglong)
                for key in (
                    'total',
                    'available',
                    'limit',
                    'commit',
                    'address',
                    'virtual',
                    'extended',
                )
            ]

        state = Status()
        state.size = ctypes.sizeof(state)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            return 0
        return min(state.available, state.commit, state.virtual)
    if hasattr(os, 'sysconf'):
        return os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    return 0


def _reserve(kind, size):
    if kind != 'rtmw' or size <= 0:
        return False
    try:
        # Keep at least a GiB free even during a pose estimate.
        return _free() >= size + 1024**3
    except (ValueError, OSError, AttributeError):
        return False


class Spatial:
    version = VERSION
    surface = press_surface
    modules = (
        press_surface,
        press_eye_guarded,
        press_pose_views,
        press_hand_pose,
        press_hand_contour,
        press_open_hand,
        press_paper,
    )

    def __init__(self, root):
        self.root = root

    def _hands(self, page, image, held, stop):
        path = local(self.root, MODEL)
        return press_open_hand.apply(
            page, image, held, rtmw=path if path.is_file() else None, reserve=_reserve, stop=stop
        )

    def _extra(self, page, image, held, base, draft, stop):
        return ()

    def _join(self, key, page, base, earlier, combined, stop):
        raise ValueError('Резкая граница на детали')

    def details(self, page, base, image, pairs, occupied, draft, previous, validate, stop):
        held = occupied.copy()
        readonly = held.view()
        readonly.setflags(write=False)
        image = image.view()
        image.setflags(write=False)
        log = {}
        accepted, checks = image, previous

        # All modules inspect the same original proof. Each can only affect
        # previously unused locations. Validate their union on the full page.
        def eyes():
            return press_eye_guarded.refine(page, image, pairs, readonly, base, draft, stop)

        def hands():
            return self._hands(page, image, readonly, stop)

        detail = (('eye_guard', eyes), ('open_hand', hands))
        extra = self._extra(page, image, readonly, base, draft, stop)
        for key, inspect in detail + extra:
            if stop():
                raise InterruptedError('Проверка мелких деталей остановлена')
            start = time.monotonic()
            try:
                trial, report = inspect()
                if trial is not image or report['changed']:
                    if trial.shape != image.shape or trial.dtype != np.uint8:
                        raise ValueError('Некорректный формат проверки')
                    mask = np.any(trial != image, axis=2)
                    if report['changed'] != int(mask.sum()) or np.any(mask & held):
                        raise ValueError('Повторная правка защищённого участка')
                    if not np.array_equal(ml.luma(trial), ml.luma(image)):
                        raise ValueError('Изменилось освещение детали')
                    if report['changed']:
                        combined = accepted.copy()
                        combined[mask] = trial[mask]
                        if (
                            press_pigment._seams(page.g, base, combined).any()
                            or press_pigment._seams(page.g, accepted, combined).any()
                        ):
                            restored = self._join(key, page, base, accepted, combined, stop)
                            adjusted = np.any(restored != accepted, axis=2)
                            if (
                                np.any(adjusted & ~mask)
                                or not np.array_equal(ml.luma(restored), ml.luma(accepted))
                                or press_pigment._seams(page.g, base, restored).any()
                                or press_pigment._seams(page.g, accepted, restored).any()
                            ):
                                raise ValueError('Не удалось согласовать границы деталей')
                            report['before_join'] = report['changed']
                            report['join_pixels'] = int(np.any(restored != combined, axis=2).sum())
                            mask = adjusted
                            report['changed'] = int(mask.sum())
                            if not report['changed']:
                                report['status'] = 'abstained'
                            combined = restored
                        validated = validate(combined)
                        accepted, checks = combined, validated
                        held |= mask
            except InterruptedError:
                raise
            except Exception as exc:
                report = dict(status='declined', reason=str(exc) or type(exc).__name__, changed=0)
            report['seconds'] = round(time.monotonic() - start, 3)
            log[key] = report
        if draft is not None:
            start = time.monotonic()
            try:
                # The paper pass may undo a small local change of light,
                # never a chroma decision. Protect all prior proposals.
                kept = held | np.any(accepted != base, axis=2)
                kept.setflags(write=False)
                proof = accepted.view()
                proof.setflags(write=False)
                trial, report = press_paper.restore(page, proof, draft, kept, stop)
                if trial is not proof or report['changed']:
                    if trial.shape != proof.shape or trial.dtype != np.uint8:
                        raise ValueError('Некорректный формат проверки бумаги')
                    mask = np.any(trial != proof, axis=2)
                    if report['changed'] != int(mask.sum()) or np.any(mask & kept):
                        raise ValueError('Изменение ранее обработанного фрагмента')
                    delta = trial[mask].astype('i2') - proof[mask]
                    if np.any(np.ptp(delta, axis=1)) or np.any(np.abs(delta) > 8):
                        raise ValueError('Изменился пигмент или превышен предел света бумаги')
                    if press_pigment._seams(page.g, base, trial).any():
                        raise ValueError('Резкая граница на бумаге')
                    validated = validate(trial)
                    accepted, checks = trial, validated
            except InterruptedError:
                raise
            except Exception as exc:
                report = dict(status='declined', reason=str(exc) or type(exc).__name__, changed=0)
            report['seconds'] = round(time.monotonic() - start, 3)
            log['plain_paper'] = report
        return accepted, checks, log
