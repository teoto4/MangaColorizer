"""Whole-body pose consensus for two hands, always in source XY coordinates."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product

import cv2
import numpy as np


Box = tuple[int, int, int, int]  # Left, top, right, bottom. Endpoints are exclusive.
PADS = (1.25, 1.52, 1.85)
POSE_WIDTH, POSE_HEIGHT = 288, 384


def _iou(first, second):
    x, y, r, b = first
    u, v, s, t = second
    intersection = max(0, min(r, s) - max(x, u)) * max(0, min(b, t) - max(y, v))
    return intersection / max(1, (r - x) * (b - y) + (s - u) * (t - v) - intersection)


@dataclass(frozen=True, slots=True, eq=False)
class View:
    subject: int
    person: Box
    side: int  # Model output side before undoing the flip.
    pad: float
    flip: bool
    joints: np.ndarray  # Shoulder, elbow, body wrist and 21 hand joints, all X,Y,score.

    def __post_init__(self):
        if self.joints.shape != (24, 3) or not np.isfinite(self.joints).all():
            raise ValueError('Ошибочные точки кисти')
        if self.side not in (0, 1) or self.pad not in PADS or type(self.flip) is not bool:
            raise ValueError('Неверный ракурс кисти')

    @property
    def key(self):
        return self.subject, self.side ^ int(self.flip)

    @property
    def bounds(self):
        xy = self.joints[3:, :2]
        return (*xy.min(0).tolist(), *xy.max(0).tolist())

    @property
    def score(self):
        return float(np.median(self.joints[3:, 2]))


@dataclass(frozen=True, slots=True, eq=False)
class Hand:
    subject: int
    person: Box
    side: int
    joints: np.ndarray
    box: Box
    span: int
    matches: int
    score: float
    spread: float


def _input(gray, box, pad, flip):
    x, y, r, b = box
    w, h = POSE_WIDTH, POSE_HEIGHT
    cx, cy = (x + r) / 2, (y + b) / 2
    step = max((r - x) / w, (b - y) / h) * pad
    matrix = np.float32([[1 / step, 0, w / 2 - cx / step], [0, 1 / step, h / 2 - cy / step]])
    crop = cv2.warpAffine(gray, matrix, (w, h), flags=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB)
    if flip:
        rgb = rgb[:, ::-1]
    mean = np.float32([123.675, 116.28, 103.53])
    dev = np.float32([58.395, 57.12, 57.375])
    data = np.ascontiguousarray(((rgb - mean) / dev).transpose(2, 0, 1)[None])
    return data, step, np.float32([cx - 0.5 * w * step, cy - 0.5 * h * step])


def _decode(u, v, step, origin, flip):
    """RTMW-x 384x288 SimCC logits have two bins per input pixel."""
    for axis, size in ((u, POSE_WIDTH), (v, POSE_HEIGHT)):
        if axis.shape != (1, 133, 2 * size) or not np.isfinite(axis).all():
            raise ValueError('Несовместимый выход RTMW-x')
    pos = np.stack((u[0].argmax(-1), v[0].argmax(-1)), axis=-1).astype('f') * 0.5
    score = np.minimum(u[0].max(-1), v[0].max(-1))
    if flip:
        pos[:, 0] = POSE_WIDTH - 1 - pos[:, 0]
    return np.column_stack((pos * step + origin, score))


def views(net, gray, boxes, poll):
    name = net.get_inputs()[0].name
    result = []
    for subject, box in enumerate(boxes):
        for pad, flip in product(PADS, (False, True)):
            poll()
            data, step, origin = _input(gray, box, pad, flip)
            u, v = net.run(None, {name: data})
            poll()
            pose = _decode(u, v, step, origin, flip)
            for side, start in enumerate((91, 112)):
                arm = pose[[5 + side, 7 + side, 9 + side]]
                joints = np.concatenate((arm, pose[start : start + 21]))
                result.append(View(subject, box, side, pad, flip, joints))
    return result


def gather(observations: list[View]) -> list[Hand]:
    """Fuse distinct views, keeping the ordering of the first qualifying observation."""
    groups = defaultdict(list)
    seen = set()
    for view in observations:
        key = (*view.key, view.pad, view.flip)
        if key in seen:
            raise ValueError('Повтор ракурса кисти')
        seen.add(key)
        # Reproduce the original gate on the five joints just proximal to the tips.
        if (
            view.score >= 1.6
            and np.median(view.joints[6::4, 2]) >= 1.1
            and view.joints[2, 2] >= 1.25
        ):
            groups[view.key].append(view)

    result = []
    for (subject, side), group in groups.items():
        boxes = [view.bounds for view in group]
        centre = max(boxes, key=lambda box: sum(_iou(box, q) > 0.09 for q in boxes))
        overlap = [v for v, box in zip(group, boxes) if _iou(box, centre) > 0.09]
        if len(overlap) < 2:
            continue
        samples = np.float32([v.joints for v in overlap])
        hand = np.median(samples, axis=0)
        xy = hand[3:, :2]
        lo, hi = (np.rint(fn(xy, axis=0)).astype(int) for fn in (np.min, np.max))
        span = int(max(hi - lo))
        if not 12 <= span <= 180:
            continue
        spread = float(np.median(np.linalg.norm(samples[:, 3:, :2] - xy, axis=2)))
        score = float(np.median(hand[3:, 2]))
        box = (*lo.tolist(), *hi.tolist())
        result.append(
            Hand(
                subject,
                group[0].person,
                side,
                hand,
                box,
                span,
                len(overlap),
                round(score, 3),
                round(spread, 2),
            )
        )
    return result
