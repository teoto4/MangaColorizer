"""Optional MOSS+ print pass. Commit only after verifying the complete page.

The caller supplies material and identity evidence collected for this scan.
Only earlier unaltered observations in the clean chapter may guide this step.
History is published by the caller after validation, never from a Fix session.
"""

from dataclasses import dataclass, replace
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from . import (
    iris_regions,
    moss_light as ml,
    moss_detail,
    press_borders,
    press_detail,
    press_edges,
    press_profiles,
    press_pattern,
    press_foliage,
    press_light,
    press_sclera,
    press_swatches,
    surface_maps,
)
from .runtime import digest, local

VERSION = 'moss-plus-1.5'


@dataclass(frozen=True)
class Page:
    g: np.ndarray
    context: np.ndarray
    candidate: np.ndarray
    precise: np.ndarray
    lock: np.ndarray
    prior: np.ndarray
    mat: np.ndarray
    owners: np.ndarray
    claims: np.ndarray
    portraits: list
    layout: dict
    reports: dict
    strength: np.ndarray | None = None
    unaltered: np.ndarray | None = None
    captions: tuple = ()


def valid_claims(claims, shape):
    """Hair IDs use int16 in memory, uint16 in PNG and uint8 in compact replays.

    Never convert before validating. A wrapped label must not free a protected
    site. The visual modules read IDs directly, without changing the owner map.
    """
    if not isinstance(claims, np.ndarray) or claims.shape != shape or not claims.size:
        return False
    if claims.dtype == np.uint8:
        return True
    return (
        claims.dtype in (np.int16, np.uint16)
        and int(claims.min()) >= 0
        and int(claims.max()) <= 255
    )


def _picture(path, expected, shape):
    if not expected or digest(path) != expected:
        raise ValueError('Изменился исходный слой цвета')
    with Image.open(path) as im:
        if im.format != 'PNG' or im.mode != 'RGB' or im.size != shape[::-1]:
            raise ValueError('Слой цвета не соответствует оригиналу')
        return np.asarray(im)


def accepted(folder, page):
    """Reconstruct exact changed pixels for each successful earlier pass in reverse order."""
    after = page.candidate
    shield = np.zeros_like(page.g, bool)
    history = {}
    for stage in ('eyes', 'seams', 'consensus', 'hands', 'second'):
        data = page.reports.get(stage) or {}
        changed = (
            data.get('pixels')
            if stage == 'eyes'
            else (
                data.get('transfer', {}).get('changed')
                if stage == 'second'
                else data.get('changed')
            )
        )
        if not changed:
            continue
        if type(changed) is not int or changed <= 0:
            raise ValueError('Некорректный счётчик правок')
        path = local(folder, folder / stage / 'prior.png')
        before = _picture(path, data.get('prior'), page.g.shape)
        touched = np.any(before != after, axis=2)
        if (
            int(touched.sum()) != changed
            or np.any(touched & page.lock)
            or not np.array_equal(ml.luma(before), ml.luma(after))
        ):
            raise ValueError('Не удалось воспроизвести предыдущую проверку цвета')
        history[stage] = dict(changed=changed, sha256=data['prior'])
        shield |= touched
        after = before
    return shield, history


def read_pairs(root, folder, page, profile):
    eye = page.reports.get('eyes', {})
    if eye.get('status') != 'hypothesis':
        return []
    sample = iris_regions.sample(
        root, folder.parent / 'scan.png', page.g.shape[::-1], page.portraits
    )
    dest = folder / 'eyes'
    task = json.loads((dest / 'task.json').read_text('utf8'))
    if (
        not sample
        or task.get('samples') != [sample]
        or not profile
        or task.get('revision') != profile
        or digest(dest / 'result.json') != eye.get('geometry')
        or eye.get('revision') != profile
    ):
        raise ValueError('Изменились измерения глаза')
    result, fields = iris_regions.read(root, dest, task)
    return list(zip(result['sites'], fields))


def read_fabric(folder, page, *, fields=None):
    proof = page.reports.get('model', {})
    if proof.get('status') != 'hypothesis':
        return None
    where = folder / 'field'
    if (
        digest(folder.parent / 'scan.png') != proof.get('scan')
        or digest(where / 'result.json') != proof.get('report')
        or digest(folder / 'aligned.png') != proof.get('aligned')
    ):
        raise ValueError('Изменилась карта материалов')
    log = json.loads((where / 'result.json').read_text('utf-8'))
    if log['profile'] != proof['revision']:
        raise ValueError('Не совпал профиль материалов')
    data = surface_maps.read_field(where, 0, log, proof['scan'])
    values = cv2.resize(data, page.g.shape[::-1])
    if fields is not None:
        from .skin_conflicts import _margin
        fields['skin'] = _margin(values)
    return values[:, :, 3] - np.max(values[:, :, :3], axis=2)


def wardrobe(page, image, margin, observations, detail):
    if margin is None or len(page.portraits) < 2:
        return image, dict(status='insufficient')
    ids, regions = press_swatches.surfaces(page, margin)
    votes = press_swatches.swatches(page, regions, observations)
    if not votes:
        return image, dict(status='abstained', regions=len(regions))
    out = press_borders.colored(page, ids, regions, votes, image, margin)
    visits = press_detail.windows(page, regions, votes)
    records = []
    if visits:
        out, records = press_detail.apply(page, out, regions, visits, detail(visits))
    result = []
    for row in regions:
        i = row['id']
        if i not in votes:
            continue
        owner = row['owner']
        result.append(
            dict(
                **row, appearance=page.portraits[owner - 1]['id'] if owner else None, vote=votes[i]
            )
        )
    return out, dict(
        status='hypothesis',
        regions=len(regions),
        proposals=result,
        detail=records,
        changed=int(np.any(out != image, axis=2).sum()),
    )


def validate(page, checks, panels, out, frozen):
    """A newly missed stroke or a changed verified local correction vetoes publication."""
    if not np.array_equal(page.candidate[frozen], out[frozen]):
        raise ValueError('Затронута ранее проверенная область')
    if not np.array_equal(out[page.lock], page.candidate[page.lock]):
        raise ValueError('Цвет пересёк защиту линий')
    final = ml.inspect(page.g, page.context, out, page.lock, panels)
    if len(final) != len(checks) or not all(
        b['panel'] == a['panel']
        and b['passed']
        and b['retained'] >= a['retained']
        and b['candidate_match'] >= a['candidate_match'] - 0.0005
        for a, b in zip(checks, final)
    ):
        raise ValueError('Проверка всех панелей не приняла новый цвет')
    return final


def _poll(stop):
    if stop():
        raise InterruptedError('Проверка печатных деталей остановлена')


def text_mask(p):
    """Reserve both independent detections. Earlier checks have their own lock."""
    h, w = p.g.shape
    layer = np.zeros((h, w), bool)
    for l, t, r, b in [*p.captions, *[c['rect'] for c in p.layout.get('texts', [])]]:
        if l >= r or t >= b or r <= 0 or b <= 0 or l >= w or t >= h:
            continue
        layer[max(0, t) : min(b, h), max(0, l) : min(w, r)] = True
    return layer


def render(
    root,
    page,
    raw,
    prior,
    checks,
    panels,
    eyes,
    observations,
    margin,
    cache,
    stop,
    detail,
    *,
    draft=None,
    evidence=None,
    previous=(),
    fields=None,
):
    """Single deterministic evaluation, without publication or updates to colour memory."""
    _poll(stop)
    text = text_mask(page)
    reserve = prior | text
    guarded = replace(page, lock=page.lock | reserve)
    keyed, chosen, profile_log = press_profiles.review_side(guarded, eyes, draft, evidence)
    saved = replace(guarded, candidate=keyed, lock=guarded.lock | chosen)
    corrected, mask, eye_log = press_sclera.clean(saved, eyes)
    active = replace(saved, candidate=corrected, lock=saved.lock | mask)
    if fields is not None:
        fields['sealed'] = active.lock
    image, tone = press_light.light_pass(active, raw, stop, aligned=draft)
    _poll(stop)
    lit = image
    image, clothes = wardrobe(active, lit, margin, observations, detail)
    excluded = np.any(lit != image, axis=2)
    del lit
    _poll(stop)
    image, patterns = press_pattern.compare(active, margin, image, previous, excluded, stop=stop)
    _poll(stop)
    image, background = press_foliage.inspect(root, active, image, cache, stop)
    _poll(stop)
    out, protection = press_edges.recover(
        active.g, active.context, active.candidate, active.lock, image, stop
    )
    final = validate(page, checks, panels, out, reserve)
    if not np.array_equal(out[mask | chosen], corrected[mask | chosen]):
        raise ValueError('Изменились измеренные границы радужки')
    _poll(stop)
    return (
        out,
        final,
        dict(
            lighting=tone,
            clothes=clothes,
            patterns=patterns,
            background=background,
            boundaries=protection,
            eyes=eye_log,
            profiles=profile_log,
            changed=int(np.any(page.candidate != out, axis=2).sum()),
            secured=int(prior.sum()),
            text=int(text.sum()),
            changed_y=int((ml.luma(out) != ml.luma(page.candidate)).sum()),
        ),
    )


def refine(
    root,
    folder,
    gray,
    context,
    candidate,
    lock,
    panels,
    labels,
    materials,
    owners,
    claims,
    portraits,
    layout,
    reports,
    checks,
    raw,
    draft,
    observations,
    cache,
    job,
    precise_sha256,
    stop,
    *,
    state=None,
    strength=None,
    unaltered=None,
    auxiliary=None,
):
    """Called inside the local project GPU reservation after a verified 1.4.1 result."""
    start = time.monotonic()
    cfg = job['config']
    if (
        job.get('personal_guidance', True)
        or cfg.get('fix_memory', True)
        or cfg.get('character_studio', True)
        or job.get('chapter', {}).get('approved')
        or cfg.get('format') != 'PNG'
        or not all(cfg.get(k) is True for k in ('moss_checks', 'skin_consensus', 'print_finish'))
    ):
        raise ValueError('Детали и свет требуют чистого MOSS+ с проверками и PNG')
    _poll(stop)
    if gray.size > 6500000:
        raise ValueError('Кадр крупнее лимита для уточнения света в памяти')
    precise = local(folder.parent.parent, folder.parent.parent / 'precise.png')
    page = Page(
        gray,
        context,
        candidate,
        _picture(precise, precise_sha256, gray.shape),
        lock,
        labels,
        materials,
        owners,
        claims,
        portraits,
        layout,
        reports,
        strength=strength,
        unaltered=unaltered,
        captions=tuple(job.get('boxes', [[], []])[1]),
    )
    directory = folder / 'press'
    directory.mkdir()
    prior, history = accepted(folder, page)
    eyes = read_pairs(root, folder, page, cfg['iris_profile'])
    fields = {} if cfg.get('color_proof') is True else None
    margin = read_fabric(folder, page, fields=fields)

    def load(windows):
        return press_detail.extra_fields(
            root, directory / 'crops', page, windows, draft, reports['model']['revision'], stop
        )

    evidence = press_profiles.proofs(state, cfg['iris_profile'])
    previous = press_pattern.evidence(state, reports.get('model', {}).get('revision'))
    out, final, data = render(
        root,
        page,
        raw,
        prior,
        checks,
        panels,
        eyes,
        observations,
        margin,
        cache,
        stop,
        load,
        draft=draft,
        evidence=evidence,
        previous=previous,
        fields=fields,
    )
    if digest(precise) != precise_sha256:
        raise ValueError('Изменился основной слой')
    if data['changed']:
        path = directory / 'prior.png'
        with path.open('xb') as f:
            Image.fromarray(candidate).save(f, 'PNG')
        data['prior'] = digest(path)
    components = [
        Path(f.__file__)
        for f in (
            press_light,
            press_edges,
            press_profiles,
            press_pattern,
            press_sclera,
            press_swatches,
            press_borders,
            press_detail,
            press_foliage,
            ml,
            moss_detail,
        )
    ]
    data.update(
        status='hypothesis',
        version=VERSION,
        precise=precise_sha256,
        history=history,
        code={p.stem: digest(p) for p in [Path(__file__), *components]},
        seconds=round(time.monotonic() - start, 3),
    )
    if fields is not None:
        print('MOSS+ · проверяю совпадение цвета, теней и реплик', flush=True)
        # Keep the verified print even when an optional module cannot import.
        try:
            from . import press_review
            out, final, review = press_review.apply(
                root, directory, page, out, fields.get('skin'), raw, draft, eyes, checks,
                panels, prior, fields['sealed'], final, job, stop, state=state, auxiliary=auxiliary,
            )
        except Exception as exc:
            review = dict(
                status='cancelled' if isinstance(exc, InterruptedError) else 'fallback',
                requested=('moss-plus-1.9' if cfg.get('light_proof') is True else
                           'moss-plus-1.8' if cfg.get('material_proof') is True else
                           'moss-plus-1.7' if cfg.get('spatial_proof') is True else 'moss-plus-1.6'),
                changed=0,
                reason=str(exc) or type(exc).__name__,
            )
        data['review'] = review
        for key, name in (('open_hand', 'кисти'), ('complexion', 'кожа'), ('costume', 'одежда'),
                          ('exposure', 'светотень')):
            detail = review.get(key) or {}
            if detail.get('status') in ('error', 'declined', 'unavailable', 'insufficient-memory', 'budget', 'seam'):
                print(f"MOSS+ · проверка пропущена ({name}) · {detail['status']}", flush=True)
        if (review.get('costume') or {}).get('trim', {}).get('status') == 'declined':
            print('MOSS+ · уточнение полос ткани пропущено', flush=True)
        if review['status'] in ('hypothesis', 'unchanged'):
            data['version'] = review['version']
        else:
            print('Оставляю проверенный MOSS+ 1.5', review.get('reason', ''), flush=True)
        if digest(precise) != precise_sha256:
            raise ValueError('Изменился основной слой')
    return out, final, data
