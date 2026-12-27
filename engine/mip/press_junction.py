"""Local withdrawal of exposure after a print → pigment → light seam.

The caller supplies the original seam mask and two already validated stages.
Never interpolate between neighbours. Never move a channel farther from the
pixel's own pre-exposure RGB. A rejected trial leaves both inputs untouched.
"""

import numpy as np
from . import moss_light as ml, press_edges, press_pigment as pg

_LIMIT = 8192
_WAVES = 8


def _gap(a, b):
    return np.abs(a.astype('i2') - b).max(-1)


def _trim(g, base, pigment, rgb, sites):
    """Project onto all four incident edge bounds while keeping integer Y."""
    if not sites.size:
        return 0
    h, w = g.shape
    y, x = np.divmod(sites, w)
    near = sites[:, None] + np.array([-w, w, -1, 1])
    inside = np.stack((y > 0, y + 1 < h, x > 0, x + 1 < w), axis=1)
    near = np.where(inside, near, sites[:, None])
    gray = g.ravel()
    soft = inside & (np.abs(gray[sites, None].astype('i2') - gray[near]) < 5)
    soft &= (_gap(base[sites, None], base[near]) < 6) | (
        _gap(pigment[sites, None], pigment[near]) < 6
    )
    # Closest feasible RGB within the original exposure's channel intervals.
    old, now = pigment[sites], rgb[sites]
    adjacent = rgb[near].astype('i2')
    low = np.maximum(np.minimum(old, now), np.where(soft[..., None], adjacent - 11, 0).max(1))
    high = np.minimum(np.maximum(old, now), np.where(soft[..., None], adjacent + 11, 255).min(1))
    trial = np.clip(now, low, high).astype('u1')
    use = (low <= high).all(1) & (trial != now).any(1)
    use &= (ml.luma(trial[:, None]) == ml.luma(now[:, None]))[:, 0]
    rgb[sites[use]] = trial[use]
    return int(use.sum())


def _rollback(g, base, pigment, rgb, front):
    """Choose a withdrawal for each unresolved or newly exposed edge."""
    a, b, _ = pg._soft_pairs(g, base, rgb, front)
    c, d, _ = pg._soft_pairs(g, pigment, rgb, front)
    u, v = np.concatenate((a, c)), np.concatenate((b, d))
    # If withdrawing one side still violates the edge, the other is mandatory.
    # One mandatory withdrawal can also cover several neighbouring edges.
    left = _gap(pigment[u], rgb[v]) < 12
    right = _gap(pigment[v], rgb[u]) < 12
    forced = np.union1d(u[~right], v[~left])
    if not (left & right).any():
        return forced
    optional = left & right & ~np.isin(u, forced) & ~np.isin(v, forced)
    u, v = u[optional], v[optional]
    # Prefer the endpoint covering more defects. Break ties by the smaller
    # RGB withdrawal, then by coordinate. No iterative graph search.
    _, index, counts = np.unique(np.concatenate((u, v)), return_inverse=True, return_counts=True)
    first, second = np.split(counts[index], 2)
    cheap = _gap(pigment[u], rgb[u]) <= _gap(pigment[v], rgb[v])
    take_left = (first > second) | ((first == second) & cheap)
    return np.union1d(forced, np.where(take_left, u, v))


def resolve(page, base, pigment, exposure, reserved, fault, stop=lambda: False):
    """Return a trial for the caller's print and panel vetoes.

    The caller has accepted both blend_edges and constrain. Reserved includes
    text, sealed areas and every earlier material decision. Only the combined
    print-to-exposure comparison has failed.
    """
    pg._poll(stop)
    g = page.g
    audit = dict(sites=int(fault.sum()), trimmed=0, withdrawn=0, waves=0)

    def decline(reason):
        return None, dict(audit, declined=reason)

    if not 0 < audit['sites'] <= _LIMIT:
        return decline('site_limit')
    held = reserved | page.lock | (g <= 32)
    if not np.array_equal(exposure[held], pigment[held]):
        raise ValueError('Изменились ранее проверенные материалы')
    out = exposure.copy(order='C')
    rgb = out.reshape(-1, 3)
    prior = pigment.reshape(-1, 3)
    initial = base.reshape(-1, 3)
    front = np.flatnonzero(fault)
    if pg._soft_pairs(g, prior, rgb, front)[0].size:
        return decline('exposure_seam')
    free = front[~held.ravel()[front] & np.any(rgb[front] != prior[front], axis=1)]
    # Same-parity vertices cannot share a grid edge. Prefer the smaller group.
    parity = (free // g.shape[1] + free % g.shape[1]) % 2
    for sites in sorted((free[parity == 0], free[parity == 1]), key=len):
        pg._poll(stop)
        audit['trimmed'] += _trim(g, initial, prior, rgb, sites)
    # A full-pixel withdrawal can expose another edge. Follow that edge only.
    for _ in range(_WAVES):
        pg._poll(stop)
        front = _rollback(g, initial, prior, rgb, front)
        if not len(front):
            break
        if held.ravel()[front].any() or (rgb[front] == prior[front]).all(1).any():
            return decline('immutable_edge')
        audit['withdrawn'] += len(front)
        if audit['withdrawn'] + audit['trimmed'] > _LIMIT:
            return decline('site_limit')
        rgb[front] = prior[front]
        audit['waves'] += 1
    pg._poll(stop)
    if pg._seams(g, base, out).any() or pg._seams(g, pigment, out).any():
        return decline('seams')
    if not np.array_equal(out[held], pigment[held]):
        raise ValueError('Изменились ранее проверенные материалы')
    # Both line tests depend only on Y. A pure trim has the exact Y already
    # accepted by constrain. A mixed exposure must pass both tests afresh.
    y = ml.luma(out)
    restored = np.flatnonzero(y != ml.luma(exposure))
    audit['restored_y'] = int(restored.size)
    if restored.size:
        if restored.size > audit['withdrawn'] or not np.array_equal(rgb[restored], prior[restored]):
            return decline('luma')
        pg._poll(stop)
        if press_edges.blocked(press_edges.geometry(g, page.context, pigment), y).any():
            return decline('strokes')
        pg._poll(stop)
        if pg._weak(g, ml.luma(pigment), y).any():
            return decline('fine_lines')
    return out, audit
