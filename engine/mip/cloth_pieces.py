"""Conservative, book-local garment evidence. No palette writes, training or sampling.

Contours and identities come only from the drawing. A previously corrected PNG
is never a donor. The print experiment and the ordinary RAW route are separate.
"""
from dataclasses import dataclass
import cv2
import numpy as np

from . import cloth_memory as memory, cloth_colour as colour, wardrobe
from .wardrobe import check

VERSION='moss-garment-pieces-1'


@dataclass
class Piece:
    book:str
    source:str
    position:int
    number:int
    pixels:int
    fraction:float
    owner:int
    purity:float
    track:int
    votes:np.ndarray
    margin:float
    grays:np.ndarray
    vector:np.ndarray
    tones:np.ndarray|None=None

    @property
    def kind(self):
        return int(self.votes.argmax())

    @property
    def ab(self):
        return self.tones[2]


def box(stats):
    x,y,a,b=map(int,stats[:4])
    return np.s_[y:y+b,x:x+a]


def analyse(row,gray,owners,tokens,votes,tracks,*,reference=None):
    """Describe each closed region separately, including disconnected layers on one figure."""
    check(gray.ndim==2 and gray.dtype==np.uint8 and list(gray.shape[::-1])==row['size']
          and owners.ndim==2 and row['book'] and row['sha256'] and gray.size<=4200000)
    memory.inspect_field(tokens,votes)
    if reference is not None:
        check(reference.shape==gray.shape+(3,) and reference.dtype==np.uint8)
        lab=colour.linear_lab(reference)
    zones,stats=memory.zones(gray)
    per=cv2.resize(owners,gray.shape[::-1],interpolation=cv2.INTER_NEAREST_EXACT)
    scores=memory.average(cv2.resize(votes,gray.shape[::-1]),zones,stats[:,4])
    margin=wardrobe.confidence(scores)
    all_pieces=[]
    for n in np.argsort(-stats[:,4])[:96]:
        size=int(stats[n,4])
        if size<max(300,.00112*gray.size):
            break
        if not n or size>.36*gray.size:
            continue
        category=int(scores[n].argmax())
        if reference is not None and (category!=3 or margin[n]<.17):
            continue
        if category not in (0,3) or scores[n,3]<-.04:
            continue
        region=box(stats[n])
        core=zones[region]==n
        labels,cnt=np.unique(per[region][core],return_counts=True)
        actor=int(labels[cnt.argmax()])
        tid=tracks.get(actor) if actor else None
        if (actor and not tid) or (reference is not None and not tid):
            continue
        local=gray[region][core]
        hist=np.percentile(local,[10,25,50,75,90]).astype('f')
        if hist[2]<35 or (not actor and (hist[1]>246 or hist[3]<65)):
            continue
        # The downsampled occupancy is a weight, not a resampled render.
        footprint=cv2.resize((zones==n).astype('f'),votes.shape[:2][::-1],interpolation=cv2.INTER_AREA)
        vector=(tokens*(footprint**1.85)[:,:,None]).sum((0,1))
        vector/=max(float(np.linalg.norm(vector)),1.e-6)
        tones=None
        if reference is not None:
            cols=lab[region][core,1:]
            order=np.argsort(local,kind='stable')
            tones=np.stack([np.median(cols[ix],axis=0)for ix in np.array_split(order,5)])
        all_pieces.append(Piece(row['book'],row['sha256'],row['position'],int(n),size,size/gray.size,
                                actor,float(cnt.max()/size),tid,scores[n],float(margin[n]),hist,vector,tones))
    return all_pieces,(zones,stats,per,scores)


def candidates(query,bank,printed):
    result=[]
    for ref in bank:
        if (ref.source==query.source or ref.book!=query.book or not ref.track or not ref.owner
                or ref.tones is None or ref.kind!=3 or ref.purity<.87 or ref.margin<.18
                or ref.fraction<.00126 or (query.track and ref.track!=query.track)):
            continue
        delta=query.grays-ref.grays
        fit=float(query.vector@ref.vector)
        if printed:
            score=fit-.0025*float(np.median(abs(delta)))-.002*abs(float(delta[3]))+.038*min(ref.fraction/.021,1.)
        else:
            score=fit-.0015*abs(float(np.median(delta)))
        if score>=.31:
            result.append((score,ref))
    return sorted(result,key=lambda v:(-v[0],v[1].source,v[1].number))


def proposal(query,bank,*,printed=False):
    """Two distinct sources agreeing on the wearer and the layer. Abstain on close rivals."""
    if query.purity<.85 or query.fraction<.0015 or (query.owner and not query.track):
        return
    if query.owner:
        if query.kind!=3 or query.margin<(.24 if printed else .22):
            return
    else:
        if query.kind not in (0,3) or query.grays[1]>246 or query.grays[3]<65:
            return
        if query.votes[3]<-.04 or query.votes[1]-query.votes[3]>.14:
            return
        if printed and (query.fraction<.021 or query.margin<.075 or query.kind!=3):
            return
    ranked=candidates(query,bank,printed)
    if len(ranked)<2:
        return
    top,best=ranked[0]
    floor=(.455 if not query.owner else .47)if printed else .485
    if top<floor or np.linalg.norm(best.ab)>35:
        return
    winners={best.source:(top,best)}
    low=(.322 if not query.owner else .385) if printed else .38
    for s,ref in ranked[1:]:
        if s<low:
            break
        distance=float(np.linalg.norm(ref.ab-best.ab))
        if ref.track!=best.track:
            if s>=top-.065:
                return
            continue
        if distance>(8. if printed else 8.6) and s>top-.04:
            return
        if distance<(6.2 if printed else 8.6):
            winners.setdefault(ref.source,(s,ref))
    if len(winners)<2:
        return
    items=list(winners.values())
    if not printed:
        second=items[1][0]
        if second<.402 or (top+second)*.5<.455:
            return
        # One nearby observation prevents a remote, unrelated scene from dominating.
        if not any(abs(query.position-p.position)<=5 for _,p in items):
            return
    curve=np.median([p.tones for _,p in items],axis=0)
    # A muted reference may just be ambient light on a neutral fabric.
    # Leave those to the existing book pass rather than retint only the torso.
    if not printed and not 16<=np.linalg.norm(curve[2])<=32:
        return
    return dict(segment=query.number,owner=query.owner,track=best.track,curve=curve.round(4).tolist(),
                score=round(top,5),sources=[dict(sha256=p.source,piece=p.number,score=round(s,5))
                                          for s,p in items])


def choose(observations,bank,planes,rgb,block,*,printed=False):
    """An unassigned cropped wearer needs multiple mutually consistent pieces, not one speck."""
    zones,stats,_,_=planes
    choices=[]
    lab=colour.linear_lab(rgb)
    for piece in observations:
        guess=proposal(piece,bank,printed=printed)
        if not guess:
            continue
        region=box(stats[piece.number])
        support=zones[region]==piece.number
        if np.mean(block[region][support])>.12:
            continue
        current=np.median(lab[region][support,1:],axis=0)
        if not printed:
            target=np.float32(guess['curve'][2])
            # Keep an already credible hue even under different light.
            if (np.linalg.norm(current-target)<16 or
                    current@target>.80*max(1.,np.linalg.norm(current)*np.linalg.norm(target))):
                continue
        choices.append((piece,guess))
    if printed:
        return choices
    out=[]
    for part,guess in choices:
        if part.owner:
            out.append((part,guess))
            continue
        review=[]
        for other,rec in choices:
            if other.owner or rec['track']!=guess['track'] or np.linalg.norm(
                    np.float32(rec['curve'][2])-np.float32(guess['curve'][2]))>6:
                continue
            a,b=stats[part.number],stats[other.number]
            x,y=np.maximum(0,np.maximum(a[:2]-b[:2]-b[2:4],b[:2]-a[:2]-a[2:4]))
            if np.hypot(x,y)>.19*min(zones.shape):
                continue
            review.append(other)
        if (len(review)>=2 and sum(p.fraction for p in review)>.012
                and any(p.kind==3 and p.votes[3]>.16 for p in review)):
            out.append((part,guess))
    return out


def automatic_skin(tags,planes):
    """Keep skin protected unless a coarse tag only grazes a different enclosed surface.

    The source outline separates these minority pixels from the hand. This
    exception is only for automatic hints, never for a protected selection.
    """
    zones,stats,_,votes=planes
    check(tags.shape==zones.shape)
    count=np.bincount(zones[tags==1],minlength=len(stats))
    spill=(count<.045*stats[:,4])&(votes[:,1]<0)&(votes[:,3]>0)
    spill[0]=False
    return (tags==1)&~spill[zones]
