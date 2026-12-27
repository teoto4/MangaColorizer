"""Publish the optional proof after, and separately from, the checked print pass."""

from hashlib import sha256
from pathlib import Path
import json
import time
from types import SimpleNamespace
import numpy as np
from PIL import Image
from . import press_proof, press_lettering, press_bubbles
from . import press_finish as pf, moss_light as ml
from .runtime import digest, local

VERSION = press_proof.VERSION
SPATIAL = 'moss-plus-1.7'
MATERIAL = 'moss-plus-1.8'
LIGHT = 'moss-plus-1.9'


def _save(directory, name, array):
    path = directory / (name + '.png')
    with path.open('xb') as f:
        Image.fromarray(array).save(f, 'PNG')
    return digest(path)


def _optional_paper(
    root, directory, page, base, image, draft, field, prior, checks, panels, job, stop
):
    if not page.captions or draft is None:
        return image, checks, dict(status='no-input', changed=0)
    estimate = press_bubbles.estimate(root, page.g, stop)
    if estimate is None:
        return image, checks, dict(status='not-installed', changed=0)
    samples, model = estimate
    out, new, log = press_lettering.restore(
        page, base, image, draft, field, prior, checks, panels, job, samples, stop
    )
    log['model'] = model
    if log['changed']:
        # Retain exact before and geometric evidence. Audits do not need a
        # model session, and never decide that a changed box was safe by fiat.
        # Bind the actual colour too. A changed output_hash in run.json cannot
        # legitimize different RGB on the exact same reclassified pixels.
        log['rgb_sha256'] = sha256(np.ascontiguousarray(out)).hexdigest()
        log['geometry'] = _save(directory, 'lettering', samples)
        log['prior'] = _save(directory, 'strict', image)
    return out, new, log


def _failure(exc, **fields):
    return dict(
        status='cancelled' if isinstance(exc, InterruptedError) else 'fallback',
        reason=str(exc) or type(exc).__name__,
        changed=0,
        **fields,
    )


def _dialogue(root, page, job, stop):
    try:
        from . import press_dialogue

        return press_dialogue.observe(root, page, job, stop)
    except InterruptedError:
        raise
    except Exception:
        return dict(status='unavailable', reason='reader_failed', signals=[], allow_automatic_action=False)


def apply(
    root,
    directory,
    page,
    base,
    field,
    raw,
    draft,
    eyes,
    checks,
    panels,
    prior,
    sealed,
    previous,
    job,
    stop,
    *,
    state=None,
    auxiliary=None,
):
    """Preserve the latest complete stage even on late cancellation or IO failure."""
    start = time.monotonic()
    requested = job.get('config', {}).get('spatial_proof', False)
    material = job.get('config', {}).get('material_proof', False)
    light = job.get('config', {}).get('light_proof', False)
    try:
        if (
            type(requested) is not bool
            or type(material) is not bool
            or (material and not requested)
            or type(light) is not bool
            or (light and not material)
        ):
            raise ValueError('Недопустимый режим дополнительной проверки')
        if job.get('config', {}).get('color_proof') is not True:
            raise ValueError('Не включена проверка 1.6')
        proof = press_proof
        modules = [
            proof,
            proof.press_cells,
            proof.press_margin_band,
            proof.press_fringe,
            proof.press_projection,
            proof.press_sclera_pair,
            proof.press_pigment,
            proof.press_shadow,
            proof.press_junction,
            press_bubbles,
            press_lettering,
        ]
        options = {}
        reading = None
        if requested:
            from . import press_spatial

            if material:
                from . import press_material

                history = None if job.get('independent') else state
                modules.append(press_material)
                if light:
                    from . import press_atelier

                    spatial = press_atelier.Atelier(
                        root, field, state=history, checks=checks, panels=panels, auxiliary=auxiliary
                    )
                    modules.append(press_atelier)
                    reading = _dialogue(root, page, job, stop)
                    spatial.reading = reading
                else:
                    spatial = press_material.Material(root, field, state=history)
            else:
                spatial = press_spatial.Spatial(root)
            if spatial.version != (LIGHT if light else MATERIAL if material else SPATIAL):
                raise ValueError('Изменилась версия проверки')
            modules.extend((press_spatial, *spatial.modules))
            options['spatial'] = spatial
        paths = [Path(v.__file__) for v in modules] + [Path(__file__)]
        code = {q.stem: digest(q) for q in paths}
        strict, updated, log = proof.review(
            page,
            base,
            field,
            raw,
            draft,
            eyes,
            checks,
            panels,
            sealed,
            stop,
            previous_checks=previous,
            **options,
        )
        log.update(code=code, strict_changed=log['changed'])
        if reading is not None:
            log['reading'] = reading
        try:
            image, updated, paper = _optional_paper(
                root, directory, page, base, strict, draft, field, prior, updated, panels, job, stop
            )
        except Exception as exc:
            image, paper = strict, _failure(exc)
        changed = int(np.any(image != base, axis=2).sum())
        if changed != log['strict_changed'] + paper['changed']:
            raise ValueError('Повторная правка одного и того же участка')
        log.update(
            status='hypothesis' if changed else 'unchanged',
            changed=changed,
            lettering=paper,
            changed_y=int(np.sum(ml.luma(base) != ml.luma(image))),
            effective_protected=log['protected'] - paper['changed'],
            seconds=round(time.monotonic() - start, 3),
        )
        if changed:
            log['prior'] = _save(directory, 'print', base)
        return image, updated, log
    except Exception as exc:
        return (
            base,
            previous,
            _failure(
                exc,
                requested=LIGHT if light else MATERIAL if material else SPATIAL if requested else VERSION,
                seconds=round(time.monotonic() - start, 3),
            ),
        )


def _verified(path, signature):
    if not signature or digest(path) != signature:
        raise ValueError('Изменились материалы проверки текста')
    return path


def verify_paper(record, job, g, image, legacy):
    """Reconstruct any reclassification for the local original-versus-PNG audit.

    A legacy mask mismatch remains a mismatch unless the two frozen layers,
    the report chain, the observed masks and the exact affected set agree.
    """
    from . import color_engine as ce

    result = job.get('color_pass', {})
    plus = result.get('moss_plus', {})
    paper = plus.get('press', {}).get('review', {}).get('lettering', {})
    if (
        result.get('version') not in (VERSION, SPATIAL, MATERIAL, LIGHT)
        or not paper.get('changed')
        or job.get('config', {}).get('color_proof') is not True
    ):
        return None
    if (
        paper.get('model', {}).get('sha256') != press_bubbles.MODEL
        or paper.get('status') != 'hypothesis'
        or job.get('personal_guidance', True)
    ):
        raise ValueError('Нет сведений о нейтральной области печати')
    folder = local(record, Path('color-engine/moss'))

    def path(name, sha):
        return _verified(local(folder, Path(name)), sha)

    def data(name, sha):
        return json.loads(path(name, sha).read_text('utf8'))

    full = data('plus/report.json', plus['report_sha256'])
    parent = data('report.json', full['parent'])
    layout = data('layout.json', parent['layout']['sha256'])
    if (
        full['version'] != result['version']
        or (
            result['version'] in (SPATIAL, MATERIAL, LIGHT)
            and (
                job.get('config', {}).get('spatial_proof') is not True
                or (result['version'] in (MATERIAL, LIGHT)) != (job['config'].get('material_proof') is True)
                or (result['version'] == LIGHT) != (job['config'].get('light_proof') is True)
                or full['press']['review']['version'] != result['version']
                or plus.get('version') != result['version']
            )
        )
        or full['source'] != job['source_hash']
        or plus.get('parent') != full['parent']
        or result.get('moss', {}).get('report_sha256') != full['parent']
        or paper.get('rgb_sha256') != sha256(np.ascontiguousarray(image)).hexdigest()
        or parent['source'] != full['source']
        or layout['source'] != full['source']
        or full['press']['review']['lettering'] != paper
    ):
        raise ValueError('Нарушена связь результата с исходником')
    with Image.open(path('plus/press/lettering.png', paper['geometry'])) as im:
        if im.mode != 'LA' or im.width > 768 or im.height > 1024:
            raise ValueError('Не та карта реплик')
        network = np.asarray(im)
    before = pf._picture(path('plus/press/strict.png', paper['prior']), paper['prior'], g.shape)
    touched = np.any(image != before, axis=2)
    lock = ce.protected(g, job) | ce.lettering(g, job)
    page = SimpleNamespace(g=g, captions=job['boxes'][1], layout=layout, lock=lock)
    words, field, count = press_bubbles.geometry(network, g.shape[::-1])
    corner, spill, match = press_lettering.suspects(
        page, words, field, pf.text_mask(page), press_lettering.permanent(g, job)
    )
    if (
        int(touched.sum()) != paper['changed']
        or np.any(touched & ~(corner | spill))
        or count != paper['detected']
        or match != paper['matched']
        or int((corner & touched).sum()) != paper['corners']
        or int((spill & touched).sum()) != paper['outside']
        or int((touched & legacy).sum()) != paper['legacy_reclassified']
        or press_lettering.signature(touched) != paper['scope']
        or press_lettering.signature(touched & legacy) != paper['legacy_scope']
        or np.any(before[legacy] != g[legacy, None])
    ):
        raise ValueError('Не подтверждено восстановление внешнего края реплик')
    return touched & legacy
