"""Anatomical part proposals for Fix. Only the original drawing defines geometry."""
import hashlib
import re
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .contracts import Context, Module, Output, Request, execute
from .knowledge import Knowledge
from .runtime import Registry, Runtime, fingerprint

ROOT = Path(__file__).resolve().parents[2]
FINE = {"nail", "detail"}


def profile(material):
    words = re.findall(r"[a-zа-яё]+", material.lower())
    if any(w.startswith(("кожан", "кожев", "рукав", "перчат", "leather", "sleeve", "armour", "armor"))
           for w in words):
        return None
    for name, prefixes in (
        ("nail", ("ногот", "ногт", "nail", "fingernail")),
        ("detail", ("сосок", "соск", "ареол", "nipple", "areola")),
        ("finger", ("палец", "пальц", "finger", "thumb")),
        ("hand", ("кисть", "кисти", "ладон", "hand")),
        ("skin", ("кожа", "кожу", "кожи", "коже", "плеч", "бедр", "живот", "груд",
                  "мышц", "skin", "breast", "torso", "arm", "leg", "body")),
    ):
        if any(word.startswith(prefixes) for word in words):
            return name
    return "skin" if set(words) & {"рука", "руки", "ноги", "нога", "руку", "ногу"} else None


def owner(job, point, frame):
    """Collapse nested detections only if there is a single linked face."""
    import semantic as s
    def contains(r, p):
        return r[0] <= p[0] < r[2] and r[1] <= p[1] < r[3]
    chapter = job.get("chapter", {})
    rects = [r for r in chapter.get("rects", []) if contains(r, point)]
    cast = chapter.get("guide", {}).get("cast", [])
    if job.get("_understanding"):
        graph,labels=job["_understanding"]
        x,y=point
        if 0<=y<labels.shape[0] and 0<=x<labels.shape[1]:
            value=int(labels[y,x])
            region=next((r for r in graph["regions"] if r["label"]==value and r["material"]=="skin"
                         and r.get("owner_status")=="confirmed"),None)
            if region is not None:
                appearance=next((a for a in graph["appearances"] if a["id"]==region["owner"]),None)
                if appearance is None:return None
                return next((item for item in cast if item["card"]["key"]==appearance["guide_key"]
                             and item["face"]==appearance["face"]),None)
    matches = []
    for item in cast:
        x, y, u, v = item["face"]
        face = ((x+u)/2, (y+v)/2)
        if contains(frame, face) and (contains(item["rect"], point)
                                    or any(contains(r, face) for r in rects)):
            matches.append(item)
    if len(matches) != 1:
        return None
    item = matches[0]
    box = item["rect"]
    if not contains(box, point):
        return None
    if any(s.intersection(r, box) < .85 * min(s.area(r), s.area(box)) for r in rects):
        return None
    return item


def proposals(gray, point, kind, sessions, retry=False):
    import object_mask as om
    x, y = point
    h, w = gray.shape
    scale = min(h, w)
    zooms = {"detail": (.33, .155, .105, .068, .06, .045),
             "nail": (.155, .105, .068, .055, .045),
             "hand": (1., .33), "finger": (1., .33, .22),
             "skin": (1., .33, .22, .155)}
    for view, factor in enumerate(zooms[kind]):
        span = max(32, round(scale * factor))
        l, t, u, v = max(0, x-span), max(0, y-span), min(w, x+span), min(h, y+span)
        if factor == 1:
            l, t, u, v = 0, 0, w, h
        crop = gray[t:v, l:u]
        if kind == "hand":
            edge = cv2.dilate(cv2.Canny(crop, 45, 115), np.ones((5, 5), "uint8"))
        feed = om.encode(sessions[0], crop)
        offsets = [(0, 0)]
        if retry:
            step = max(3, round(.007 * scale))
            offsets = [(step, 0), (-step, 0), (0, step), (0, -step)]
        if kind == "hand":
            step = max(8, round(.035 * scale))
            offsets += [(step, 0), (-step, 0), (0, -step), (0, step),
                        (step, -step), (-step, -step)]
        for dx, dy in offsets:
            p = [x-l+dx, y-t+dy]
            if not (0 <= p[0] < u-l and 0 <= p[1] < v-t):
                continue
            masks, scores = om.decode(sessions[1], feed, [[p, [0, 0]]], [[1, -1]], crop.shape)
            for raw, score in zip(masks.reshape(-1, 256, 256), scores.ravel()):
                if not np.isfinite(score) or score < .09:
                    continue
                m = cv2.resize(raw, crop.shape[::-1]) > 0
                if not m[y-t, x-l]:
                    continue
                m = om.component(m, x-l, y-t, 0)
                area = int(m.sum())
                if area < 22 or area > .19 * crop.size:
                    continue
                a, b, mw, mh = cv2.boundingRect(m.astype("uint8"))
                if min(mw, mh) < 4:
                    continue
                if ((a == 0 and l) or (b == 0 and t) or (a+mw == u-l and u < w)
                        or (b+mh == v-t and v < h)):
                    continue
                if kind in FINE:
                    # Reject long appendages (e.g. jewellery) attached to a compact detail.
                    if max(mw, mh) > max(18, .082*scale) or area < .48*mw*mh:
                        continue
                    if max(mw, mh) > (1.65 if kind == "detail" else 2.)*min(mw, mh):
                        continue
                elif kind == "hand":
                    if not (.003*scale**2 < area < .085*scale**2) or max(mw, mh) < .10*scale:
                        continue
                    # A proposal crossing the empty interior of an adjacent limb
                    # has little support along its outer border.
                    rim = cv2.morphologyEx(m.astype("uint8"), cv2.MORPH_GRADIENT,
                                           np.ones((3, 3), "uint8")) > 0
                    if np.mean(edge[rim] > 0) < .73:
                        continue
                elif area > (.028 if kind == "finger" else .13) * scale**2 or score < .42:
                    continue
                yield view, float(score), om.place(gray, m, (l, t, u, v))


def consensus(rows, kind):
    """One vote per zoom, independent of how many masks the decoder returns."""
    ranked = []
    for view, score, mask in rows:
        area = int(mask.sum())
        votes = {view: (1., mask)}
        for index, confidence, other in rows:
            if index == view:
                continue
            inter = np.count_nonzero(mask & other)
            iou = inter / (area + np.count_nonzero(other) - inter)
            if iou < (.39 if kind in FINE else .52):
                continue
            if index not in votes or votes[index][0] < iou:
                votes[index] = (iou, other)
        if len(votes) < 2:
            continue
        rank = score + .42 * sum(v[0] for v in votes.values())
        if kind == "hand":
            rank += min(1., area / max(1, .019 * mask.shape[0] * mask.shape[1]))
        ranked.append((rank, mask, votes))
    if not ranked:
        return None
    _, anchor, votes = max(ranked, key=lambda x: x[0])
    support = np.mean([m for _, m in votes.values()], axis=0)
    # A thin fragment can vanish when one of the views sees only the core.
    region = (support >= .49) | (anchor & (support >= .32))
    if kind == "detail":
        # A highlight can be more repeatable than the enclosing detail. Only
        # move up one level if two zooms agree on a compact parent contour.
        parents = [(v, m) for v, _, m in rows if 1.6*region.sum() < m.sum() < 5*region.sum()
                   and np.count_nonzero(m & region) >= .85*region.sum()]
        for i, (view, m) in enumerate(parents):
            for other, peer in parents[i+1:]:
                overlap = np.count_nonzero(m & peer)
                if view != other and overlap > .76*max(m.sum(), peer.sum()):
                    return region | m | peer, len(votes)
    if kind == "finger":
        # Fine crops can lose the root of a finger. Keep the wide view when
        # it agrees with the outline and adds only a narrow margin.
        for view, score, m in rows:
            if view == 0 and score > .65 and np.count_nonzero(m & region) > .84*max(m.sum(), region.sum()):
                region |= m
    if kind == "hand":
        for _, _, m in rows:
            if np.count_nonzero(m & anchor) >= .64 * anchor.sum() and m.sum() < 1.55 * anchor.sum():
                region |= m
    return region, len(votes)


def recover_cast(gray, rgb, region, blocked):
    """Recover a chromatic spill only inside an ink-bounded cell near the mask."""
    from review import lab
    ab = lab(rgb)
    hue = np.median(ab[region], axis=0)
    if np.linalg.norm(hue) < 12 or min(hue) > -5:
        return region
    spill = (ab @ (hue / np.linalg.norm(hue))) > 5
    if np.count_nonzero(region & spill) < .55*region.sum():
        return region
    cells = spill & (gray > 78) & ~blocked
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cells.astype("uint8"), connectivity=4)
    area = stats[:, 4]
    distance = cv2.distanceTransform((~region).astype("uint8"), cv2.DIST_L2, 3)
    reach = min(45, .55*np.sqrt(region.sum()))
    hits = np.bincount(labels[region], minlength=n)
    close = np.bincount(labels[distance < reach], minlength=n)
    keep = (hits > 3) & (hits > .05*area) & (close >= .98*area)
    keep[0] = False
    result = region | (keep[labels] & (distance < reach))
    return result if result.sum() < 1.45*region.sum() else region


def refine(gray, region, blocked, point, kind):
    """Fill small internal omissions and follow bounded ink cells near a stable mask."""
    free = ~blocked & (gray > 46)
    if not free[point[1], point[0]]:
        return None
    # Operate before cutting away hatching. A single line can split a whole part.
    k = max(3, min(9, int(np.sqrt(region.sum()) * .08) | 1))
    closed = cv2.morphologyEx(region.astype("uint8"), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    distance = cv2.distanceTransform((~closed).astype("uint8"), cv2.DIST_L2, 3)
    margin = max(2, min(24, np.sqrt(closed.sum()) * .22))
    edges = cv2.Canny(gray, 45, 115)
    cells = free & (edges == 0)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cells.astype("uint8"), connectivity=4)
    area = stats[:, 4]
    hits = np.bincount(labels[closed], minlength=n)
    nearby = np.bincount(labels[distance <= margin], minlength=n)
    keep = (hits > .36 * area) & (nearby == area) & (hits > 2)
    keep[0] = False
    result = (closed | keep[labels]) & free
    if result.sum() > 1.65 * region.sum():
        result = closed & free
    return result if result[point[1], point[0]] and result.sum() >= 12 else None


class PartStage:
    module = Module.UNDERSTANDING
    version = "part-sam-v3"

    def __init__(self, gray, rgb, blocked):
        self.gray, self.rgb, self.blocked = gray, rgb, blocked
        self.mask = None

    def run(self, context, request):
        kind = request.parameters["profile"]
        point = request.parameters["point"]
        with context.runtime.stage("mask") as (model, sessions):
            if model.backend != "onnx" or len(sessions) != 2:
                raise ValueError("Expected a SAM encoder and decoder")
            rows = list(proposals(self.gray, point, kind, sessions))
            chosen = consensus(rows, kind)
            if chosen is None and kind in FINE:
                # Move the prompt off a specular highlight. Each proposal must
                # still contain the original tap and agree at two scales.
                rows.extend(proposals(self.gray, point, kind, sessions, retry=True))
                chosen = consensus(rows, kind)
            version = model.version()
            version.update(onnxruntime=ort.__version__, opencv=cv2.__version__,
                           providers=[net.get_providers() for net in sessions])
        if chosen:
            self.mask = refine(self.gray, chosen[0], self.blocked, point, kind)
            if self.mask is not None and kind == "skin":
                self.mask = recover_cast(self.gray, self.rgb, self.mask, self.blocked)
        self.info = dict(profile=kind, proposals=len(rows), views=chosen[1] if chosen else 0,
                         pixels=int(self.mask.sum()) if self.mask is not None else 0)
        if self.mask is not None:
            self.info["mask_hash"] = hashlib.sha256(np.packbits(self.mask)).hexdigest()
        return Output("part.proposal", self.info, (version,))


def select(g, rgb, blocked, frame, point, kind, job):
    import semantic as s
    import object_mask as om
    stage = PartStage(s.crop(g, frame), s.crop(rgb, frame), s.crop(blocked, frame))
    actor = owner(job, point, frame)
    page = job.get("source_hash") or hashlib.sha256(g.tobytes()).hexdigest()
    args = dict(point=[point[0]-frame[0], point[1]-frame[1]], frame=list(frame), profile=kind,
                actor=actor["card"]["key"] if actor else None)
    inputs = dict(page=page, guard=hashlib.sha256(np.packbits(stage.blocked)).hexdigest(),
                  rgb=hashlib.sha256(stage.rgb.tobytes()).hexdigest())
    request = Request(fingerprint([page, args]), inputs, args, None)
    db = Knowledge(ROOT / "Logs/platform/knowledge.sqlite3")
    context = Context("fix/" + page, db, Runtime(Registry(ROOT)))
    revision = execute(stage, context, request)
    if stage.mask is None:
        return None
    return om.place(g, stage.mask, frame), dict(stage.info, actor=args["actor"],
                                               revision=revision, entity=request.entity)
