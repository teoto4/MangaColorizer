"""Cross-check pigment after the verified MOSS+ 1.5 print pass.

All evidence belongs to this page. No annotations, memory writes, file IO
or extra image generators. The caller retains the verified print fallback.
"""

from dataclasses import replace
import numpy as np
from . import moss_light as ml, press_cells, press_projection, press_sclera_pair
from . import press_edges, press_margin_band, press_fringe, press_shadow, press_pigment
from . import press_junction
from .press_finish import text_mask, validate

VERSION = 'moss-plus-1.6'


def _poll(stop):
    if stop():
        raise InterruptedError('Проверка итогового цвета остановлена')


def review(
    page,
    base,
    skin,
    raw,
    draft,
    pairs,
    checks,
    panels,
    sealed,
    stop=lambda: False,
    *,
    previous_checks=None,
    spatial=None,
):
    """Keep source ink locks distinct from the earlier colour checks in sealed."""
    _poll(stop)
    g = page.g
    if (
        base.shape != (*g.shape, 3)
        or base.dtype != np.uint8
        or page.lock.dtype != np.bool_
        or page.lock.shape != g.shape
        or sealed.shape != g.shape
        or sealed.dtype != np.bool_
    ):
        raise ValueError('Несовместимые данные после проверки страницы')
    text = text_mask(page)
    lock = page.lock | sealed | text | (g <= 32)
    protected = replace(page, lock=lock)
    if not np.array_equal(base[page.lock | text], page.candidate[page.lock | text]):
        raise ValueError('Защита не относится к этой версии')
    # Preserve the tone of the older result inside reservations.
    out, band = press_margin_band.caption_margin(protected, base, text, stop)
    if band['changed']:
        out, near = press_edges.recover(g, page.context, base, lock, out, stop)
    else:
        near = None
    _poll(stop)
    image, hair = press_fringe.inspect(protected, out, text, stop, strict=False)
    if hair['changed']:
        image, rim = press_edges.recover(g, page.context, base, lock, image, stop)
    else:
        rim = None
    before = ml.luma(image)
    _poll(stop)
    frozen = lock | np.any(image != base, axis=2)
    if draft is None or raw is None:
        projection = dict(status='unavailable', changed=0)
    else:
        alt = press_projection.alternate(g, raw)
        image, projection = press_projection.correct(
            protected, image, draft, alt, frozen, stop, raw=raw
        )
        del alt
        if projection['changed']:
            frozen |= np.any(image != base, axis=2)
    _poll(stop)
    # Shadows are contextual proposals within the same surface and frame.
    # An unlabelled gap may receive colour. It never votes on the next region.
    image, shadow = press_shadow.tone(protected, image, skin, frozen, stop)
    if shadow['changed']:
        frozen |= np.any(image != base, axis=2)
    _poll(stop)
    image, contours = press_cells.apply(protected, image, skin, frozen, stop)
    if contours['changed']:
        frozen |= np.any(image != base, axis=2)
    last = replace(protected, lock=frozen)
    image, eyes = press_sclera_pair.clean(last, image, pairs, stop)
    _poll(stop)
    if not np.array_equal(ml.luma(image), before) or not np.array_equal(image[lock], base[lock]):
        raise ValueError('Нарушена защита линий или освещения')
    image, transitions = press_pigment.blend_edges(page, base, image, lock, stop)
    final = validate(page, checks, panels, image, text)
    _poll(stop)
    # Tone proposals cannot overturn semantic decisions or earlier local
    # repairs. A failed exposure is independent of the pigment-only fixes.
    # Exposure may ease an existing caption taper *outside* the reserve.
    # Freezing the entire ramp as a new material produces a second rim.
    reserved = lock | np.any(image != out, axis=2)
    del out
    pigment, pigment_checks = image, final

    def validate_tone(candidate):
        if not np.array_equal(candidate[reserved], pigment[reserved]):
            raise ValueError('Изменились ранее проверенные материалы')
        result = validate(page, checks, panels, candidate, text)
        if any(a['retained'] < b['retained'] for a, b in zip(result, pigment_checks)):
            raise ValueError('Ослаблены штрихи после коррекции света')
        return result

    extra = {'surface': spatial.surface} if spatial is not None else {}
    proposed, tone = press_pigment.restore(page, image, reserved, stop, **extra)
    if tone['changed']:
        tone['proposed'] = tone['changed']
        adjusted, light = press_pigment.constrain(page, image, proposed, reserved, stop, **extra)
        tone['validation'] = light
        if light.get('declined'):
            tone.update(status='declined', changed=0, reason=light['declined'])
        else:
            try:
                effective = validate_tone(adjusted)
            except ValueError as exc:
                tone.update(status='declined', reason=str(exc), changed=0)
            else:
                tone['changed'] = int(np.any(adjusted != image, axis=2).sum())
                image, final = adjusted, effective
        del adjusted
    del proposed
    _poll(stop)
    if previous_checks is None:
        previous_checks = ml.inspect(g, page.context, base, page.lock, panels)

    def verify_print(candidate, result):
        _poll(stop)
        if not np.array_equal(candidate[lock], base[lock]):
            raise ValueError('Изменились ранее защищённые детали')
        if len(result) != len(previous_checks) or any(
            c['panel'] != d['panel'] or c['retained'] < d['retained'] or not d['passed']
            for c, d in zip(result, previous_checks)
        ):
            raise ValueError('Ослаблены штрихи печатного прохода')
        y = ml.luma(candidate)
        if not np.array_equal(y, ml.luma(base)):
            ref = press_edges.geometry(g, page.context, base)
            if press_edges.blocked(ref, y).any():
                raise ValueError('Проверка тонких линий не пройдена')

    verify_print(image, final)
    fault = press_pigment._seams(g, base, image)
    if fault.any():
        # Only a cross-stage seam is eligible. Earlier vetoes still reach 1.5.
        if image is pigment or press_pigment._seams(g, base, pigment).any():
            raise ValueError('Появилась новая резкая граница на ровном участке')
        verify_print(pigment, pigment_checks)
        trial, joint = press_junction.resolve(page, base, pigment, image, reserved, fault, stop)
        tone['junction'] = joint
        if trial is not None:
            try:
                effective = validate_tone(trial)
                verify_print(trial, effective)
            except ValueError as exc:
                joint['declined'] = str(exc)
                trial = None
        count = int(np.any(trial != pigment, axis=2).sum()) if trial is not None else 0
        joint.update(before=int(tone['changed']), retained=count)
        if count:
            image, final, tone['changed'] = trial, effective, count
        else:
            image, final = pigment, pigment_checks
            joint.setdefault('declined', 'seams')
            tone.update(status='declined', reason=joint['declined'], changed=0)
        _poll(stop)
    details = {}
    if spatial is not None:

        def check_detail(candidate):
            checked = validate(page, checks, panels, candidate, text)
            verify_print(candidate, checked)
            return checked

        occupied = reserved | np.any(pigment != base, axis=2)
        image, final, details = spatial.details(
            page, base, image, pairs, occupied, draft, final, check_detail, stop
        )
        _poll(stop)
    changed = int(np.any(image != base, axis=2).sum())
    return (
        image,
        final,
        dict(
            version=spatial.version if spatial is not None else VERSION,
            status='hypothesis' if changed else 'unchanged',
            margin=band,
            margin_check=near,
            fringe=hair,
            fringe_check=rim,
            projection=projection,
            shadow=shadow,
            contours=contours,
            paired_eyes=eyes,
            pigment=tone,
            transitions=transitions,
            protected=int(lock.sum()),
            changed=changed,
            changed_y=int(np.sum(ml.luma(base) != ml.luma(image))),
            panels=len(final),
            **details,
        ),
    )
