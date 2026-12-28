"""Remove a contradicted tint instruction. Never draw a new costume or change a source pixel."""
import numpy as np
from . import wardrobe as w,cloth_memory as cm,cloth_paper as paper,material_review as review

VERSION='moss-guide-cell-check-1'


def decide(gray,hints,legacy,proposal,ids,stats):
    w.check(gray.dtype==hints.dtype==np.uint8 and hints.shape==ids.shape==gray.shape and
            legacy.shape==proposal.shape==gray.shape+(4,) and ids.dtype.kind in 'iu' and
            ids.min()>=0 and int(ids.max())<len(stats) and np.all(hints<=3))
    area=stats[:,4]
    w.check(np.array_equal(np.bincount(ids.ravel(),minlength=len(area)),area))
    # A hand over a shirt can fool a close-up. The gap between fingers must remain
    # a shirt when the same cell extends into the body of the garment.
    cells=cm.average(proposal,ids,area)
    support=w.confidence(cells)
    choice=cells.argmax(1)
    ok=(area>=160)&(area<.20*gray.size)&np.isin(choice,review.PAIR)&(support>.07)
    ok[0]=False
    evidence=review.evidence(legacy,proposal)
    facing=np.isin(hints,review.PAIR)&(hints!=choice[ids])
    clear=(facing&(evidence==choice[ids])&ok[ids]&(gray>44))
    ordered=proposal.argmax(2)
    strong=(ordered!=choice[ids])&(w.confidence(proposal)>.16)
    def count(m):
        return np.bincount(ids[m],minlength=len(area))
    candidates=count(facing)
    hits=count(clear)
    disagreement=count(strong)
    winner=ok&(hits>=80)&(hits>=candidates*.38)&(disagreement<area*.12)
    # Withdraw hints for a coherent patch instead of cutting isolated holes.
    # No positive garment/skin prior. The generator gets its original grey input.
    veto=winner[ids]&facing&(gray>=24)
    notes=[dict(cell=int(i),material=w.LABELS[choice[i]],area=int(area[i]),
                direct=int(hits[i]),objections=int(disagreement[i]),conflict=int(candidates[i]),
                confidence=round(float(support[i]),5))for i in np.flatnonzero(winner)]
    return veto,notes


def withdraw(gray,art,hints,marked,targets,base,detail):
    original,candidate,ids,stats=review.preview(gray,base,detail)
    veto,notes=decide(gray,hints,original,candidate,ids,stats)
    out,labels,regions,claims,delta=paper.exclude(gray,art,hints,marked,targets,veto)
    w.check(np.array_equal(regions[~veto],marked[~veto]) and
            np.array_equal(out[~veto],art[~veto]) and not labels[veto].any() and
            np.all(out[veto]==gray[veto,None]) and not np.any(veto&(hints==2)))
    delta.update(cells=notes,total=int(veto.sum()),fabric=int((veto&(hints==3)).sum()),
                 skin=int((veto&(hints==1)).sum()))
    return out,labels,regions,claims,veto,delta
