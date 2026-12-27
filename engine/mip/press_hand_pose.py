"""Corroborate existing page hand proposals, including figures lacking a portrait.

A figure is a search window only. Its colour and its unobserved joints never
become a reference for any other figure.
"""

from dataclasses import dataclass
from operator import index
from pathlib import Path
import hashlib

import numpy as np
from . import moss_light as ml
from . import press_pose_views as fp
from . import hand_shapes

DIGEST = 'bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054'
MAX_WINDOWS = 4


def poll(stop):
    if stop():
        raise InterruptedError('Проверка видимой кисти остановлена')


def region(rect):
    x, y, r, b = rect
    return np.s_[y:b, x:r]


def valid_rect(rect, shape):
    x, y, r, b = map(index, rect)
    if not (0 <= x < r <= shape[1] and 0 <= y < b <= shape[0]):
        raise ValueError('Окно кисти вне страницы')
    return x, y, r, b


def extent(rect):
    x, y, r, b = rect
    return max(b - y, r - x)


def covers(box, pt, pad=0):
    x, y, r, b = box
    return x - pad <= pt[0] < r + pad and y - pad <= pt[1] < b + pad


def bias(a):
    return a[..., 0].astype('i2') - a[..., 2]


def warm(a, floor=14):
    rb = bias(a)
    rg = a[..., 0].astype('i2') - a[..., 1]
    return (rb >= floor) & (rb <= 107) & (rg >= 0.10 * rb) & (rg <= 0.90 * rb)


def support(p, image, s):
    ref, ctx, now = p.precise[s], p.context[s], image[s]
    before, alt, rb = bias(ref), bias(ctx), bias(now)
    gb = now[..., 1].astype('i2') - now[..., 2]
    # The existing cool-object check handles blue patches. This pass only
    # considers weakly coloured surfaces corroborated by the earlier layers.
    neutral = (rb >= -10) & (rb < 22) & (gb <= 5) & (np.ptp(now, axis=2) <= 34)
    paired = warm(ref) & warm(ctx)
    y = ml.luma(now)
    missed = (
        paired
        & neutral
        & (before >= 28)
        & (before >= rb + 12)
        & (alt >= rb + 2)
        & (y >= 64)
        & (y < 238)
    )
    return paired, missed


@dataclass(frozen=True)
class Request:
    number: int
    rect: tuple
    figures: tuple
    focus: int
    signal: bool


def proposals(p, image, frozen, stop):
    """Cheap material disagreement can veto a page before CPU pose inference."""
    source = p.reports.get('hands') or {}
    if source.get('detector') != hand_shapes.MODEL or source.get('method') != hand_shapes.VERSION:
        return [], []
    locations = source.get('proposals', [])
    figures = (p.reports.get('owners') or {}).get('figures', [])
    if len(locations) > 32 or len(figures) > 128:
        raise ValueError('Неожиданно много областей кисти')
    calls, log = [], []
    for i, record in enumerate(locations):
        poll(stop)
        x, y, r, b = rect = valid_rect(record['rect'], p.g.shape)
        item = dict(index=i, rect=list(rect), reason='detector')
        log.append(item)
        views = set(record.get('views', ())) & {'page640', 'page960', 'panel', 'tile'}
        if not 0.60 <= float(record.get('score', 0)) <= 1 or len(views) < 3:
            continue
        if not 22 <= extent(rect) <= min(320, 0.18 * max(p.g.shape)) or min(r - x, b - y) < 12:
            item['reason'] = 'scale'
            continue
        boxes = []
        for f in figures:
            if not 0.50 <= float(f.get('score', 0)) <= 1:
                continue
            box = valid_rect(f['rect'], p.g.shape)
            if covers(box, ((x + r) / 2, (y + b) / 2)) and box not in boxes:
                boxes.append(box)
        if not boxes or len(boxes) > MAX_WINDOWS:
            item['reason'] = 'figure'
            continue
        s = region(rect)
        clear = ~frozen[s] & (p.g[s] >= 146) & (p.claims[s] == 0)
        skin = clear & (p.prior[s] == 1) & (p.mat[s] == 1)
        pair, miss = support(p, image, s)
        hits = int(np.sum(miss & clear))
        seeds = int(np.sum(skin & pair))
        item.update(seeds=seeds, focus=hits, figures=len(boxes))
        signal = hits >= max(28, 0.025 * clear.size) and seeds >= max(38, 0.055 * clear.size)
        item['reason'] = 'pose' if signal else 'no-deficit'
        calls.append(Request(i, rect, tuple(boxes), hits, signal))
    return calls, log


def windows(requests):
    boxes = []
    for request in requests:
        if request.signal:
            for f in request.figures:
                if f not in boxes:
                    boxes.append(f)
    return boxes


def infer(path, gray, boxes, stop):
    """One local on-demand session, sequential CPU, no compiled model cache."""
    poll(stop)
    path = Path(path)
    if not path.is_absolute() or path.as_posix().startswith('//'):
        raise ValueError('Требуется локальная абсолютная модель RTMW')
    path = path.resolve(strict=True)
    if path.as_posix().startswith('//') or not path.is_file() or path.stat().st_size != 229320930:
        raise ValueError('Модель RTMW не совпадает с проверенной')
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            poll(stop)
            digest.update(chunk)
    if digest.hexdigest() != DIGEST:
        raise ValueError('Не совпал SHA-256 RTMW')
    import onnxruntime as rt

    opt = rt.SessionOptions()
    opt.execution_mode = rt.ExecutionMode.ORT_SEQUENTIAL
    opt.inter_op_num_threads = 1
    opt.intra_op_num_threads = 2
    opt.enable_cpu_mem_arena = False
    opt.enable_mem_pattern = False
    opt.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opt.log_severity_level = 3
    poll(stop)
    net = rt.InferenceSession(str(path), sess_options=opt, providers=['CPUExecutionProvider'])
    try:
        if net.get_providers() != ['CPUExecutionProvider']:
            raise ValueError('Для оценки кисти требуется CPU')
        return fp.views(net, gray, boxes, lambda: poll(stop))
    finally:
        del net


def candidates(request, hands, observations):
    """A cropped source can hide the elbow. Require reliable wrist and fingers."""
    for hand in hands:
        if tuple(hand.person) not in request.figures:
            continue
        span, pt = hand.span, hand.joints
        iou = hand_shapes.iou(hand.box, request.rect)
        if (
            iou < 0.18
            or hand.matches < 4
            or hand.score < 2.25
            or hand.spread > 0.085 * span
            or not 16 <= span <= 230
            or not 0.36 <= span / extent(request.rect) <= 1.18
            or min(pt[2, 2], pt[3, 2]) < 1.75
            or float(pt[1, 2]) < 1.25
            or np.median(pt[[7, 11, 15, 19, 23], 2]) < 1.9
            or np.linalg.norm(pt[3, :2] - pt[2, :2]) > 0.20 * span
        ):
            continue
        group = [
            v
            for v in observations
            if v.key == (hand.subject, hand.side)
            and tuple(v.person) == tuple(hand.person)
            and hand_shapes.iou(v.bounds, request.rect) >= 0.16
            and v.score >= 1.60
            and np.linalg.norm(v.joints[3, :2] - pt[3, :2]) <= 0.20 * span
        ]
        if len(group) < 4 or len({v.flip for v in group}) < 2 or len({v.pad for v in group}) < 2:
            continue
        if not covers(hand.person, pt[3, :2], 0.08 * span):
            continue
        forearm = np.linalg.norm(pt[1, :2] - pt[3, :2])
        if not 0.55 * span < forearm < 6.5 * span:
            continue
        yield (
            hand,
            group,
            dict(
                box=list(hand.box),
                person=list(hand.person),
                iou=round(float(iou), 3),
                views=len(group),
                score=hand.score,
                scatter=hand.spread,
                side=hand.side,
            ),
        )


def owner(p, hand, panel):
    data = p.reports.get('owners') or {}
    ids = {
        i for i, f in enumerate(data.get('figures', [])) if tuple(f['rect']) == tuple(hand.person)
    }
    rows = [r for r in data.get('rows', []) if r.get('figure') in ids]
    if len(ids) != 1 or len(rows) > 1:
        return None
    if not rows:
        return 0
    row = rows[0]
    actor = row.get('index')
    order = sorted(
        p.layout.get('panels', []),
        key=lambda t: -(t['rect'][2] - t['rect'][0]) * (t['rect'][3] - t['rect'][1]),
    )
    if (
        not isinstance(actor, int)
        or not 0 < actor <= len(p.portraits)
        or not 0 < panel <= len(order)
        or row.get('portrait') != p.portraits[actor - 1].get('id')
        or row.get('frame') != order[panel - 1].get('id')
    ):
        return None
    return actor
