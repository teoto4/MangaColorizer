"""Recheck blank OCR rectangles against a registered print donor, without touching type."""
import cv2
import numpy as np

VERSION = 'ink-guard/6'


def _spread(m, radius):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    return cv2.dilate(m.astype('uint8'), kernel) > 0


def permanent(scan, guard, locked):
    """Keep distinct hard masks for the translation, polygons and printed letter faces."""
    if (scan.dtype != np.uint8 or scan.ndim != 2 or
            any(m.shape != scan.shape or m.dtype != np.bool_ for m in (guard,locked))
            or np.any(locked & ~guard)):
        raise ValueError('Несовместимые маски печати.')
    core = scan <= 122
    m, dark = cv2.connectedComponents(core.astype('uint8'))
    inside = np.bincount(dark[guard], minlength=m)
    outside = np.bincount(dark[~guard], minlength=m)
    glyph = core & (inside[dark] >= 3*outside[dark])
    # A long stroke crossing the box is usually linework. Preserve its black ink
    # too, but do not add a white outlining stripe along the entire contour.
    ink = core | _spread(glyph, 1) | (
        cv2.dilate(((scan < 54) & glyph).astype('uint8'), np.ones((3,3),'uint8')) > 0)
    # Inverted type, hollow sound effects and small counters can be as bright as
    # paper. Test connectivity on the uncut page so the box edge is never a stroke.
    n, labels, stats, _ = cv2.connectedComponentsWithStats((scan > 150).astype('uint8'),connectivity=4)
    area = stats[:,cv2.CC_STAT_AREA]
    light = np.bincount(labels[scan >= 238], minlength=n)
    exterior = np.bincount(labels[~guard], minlength=n)
    border = np.bincount(labels[_spread(glyph,2)],minlength=n)
    enclosed = (exterior <= .02*area) & ((light > .55*area) | (area < 56)) & (border > 0)
    enclosed[0] = False
    bright = (scan >= 227) & _spread(glyph, 2)
    return locked | (guard & (ink | bright | enclosed[labels]))


def restore(scan, current, donor, guard, locked):
    """Only unpainted paper in OCR rectangles may be replaced. No re-render or writes.

    Both surrounding evidence and a registered colour donor are required. The
    returned mask is the actual diff, not a suggestion for editing more pixels.
    """
    fixed = permanent(scan, guard, locked)
    if any(im.shape != scan.shape+(3,) or im.dtype != np.uint8 for im in (current,donor)):
        raise ValueError('Для проверки нужны совмещённые страницы одного размера.')
    inside,fill_outside=outside_colour(scan,current,donor,guard,locked)
    fixed |= inside
    permitted = guard & ~fixed & (np.ptp(current,axis=2) <= 1)
    result = current.copy()
    chroma = np.ptp(donor,axis=2)
    # Match the protected and unprotected sides at each seam. Large bubbles,
    # paper borders and neutral onomatopoeia must not seed a correction.
    outer = ~guard & (np.ptp(current,axis=2) >= 13) & (scan > 122)
    outer &= cv2.absdiff(current,donor).max(axis=2) <= 12
    near = _spread(outer, 4)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((guard & ~locked).astype('uint8'))
    regions = []
    for i in range(1,count):
        x,y,w,h,area = map(int,stats[i])
        if area < 48 or area > .14*scan.size:
            continue
        z = np.s_[y:y+h,x:x+w]
        available = (labels[z]==i) & permitted[z]
        strong = (chroma[z] >= 16) & available
        if strong.sum() < 25 or (strong & near[z]).sum() < max(7,.09*min(w,h)):
            continue
        # A dark outline separates regions. Only a connected side with a colour
        # continuation from outside the rectangle can supply a large patch.
        n, chunks = cv2.connectedComponents(available.astype('uint8'),connectivity=4)
        sizes = np.bincount(chunks.ravel(),minlength=n)
        seeds = np.bincount(chunks[near[z] & strong],minlength=n)
        pigment = np.bincount(chunks[strong],minlength=n)
        usable = (sizes >= 12) & (seeds >= 3) & (pigment >= .10*sizes)
        if strong.sum() < .07*area:
            # A large sound-effect box can clip the very tip of a coloured
            # object. Judge only the connected piece behind the contour. A
            # small patch touching paper or shadow alone is insufficient.
            touch = _spread(outer,1)[z] & strong
            seam = np.bincount(chunks[touch],minlength=n)
            usable &= ((seeds >= 12) & (seam >= 5) & (pigment >= .50*sizes)
                       & (sizes <= .12*area))
        else:
            if not usable[1:].any():
                continue
            # Isolated regions in the same patch (a seam, small ornament or folds)
            # may be separated from the edge even though the donor has strong colour.
            usable |= (sizes>=8) & (pigment >= .30*sizes)
        usable[0] = False
        fill = usable[chunks]
        if fill.sum() < 24:
            continue
        result[z][fill] = donor[z][fill]
        regions.append(dict(box=[x,y,x+w,y+h],released=int(fill.sum()),
                            support=int(seeds[usable].sum()),corner=bool(strong.sum()<.07*area)))
    actual = np.any(current != result,axis=2)
    if (actual & (~guard | fixed)).any():
        raise ValueError('Изменились буквы или рисунок вне зоны проверки.')
    extra=fill_outside & ~actual
    result[extra]=donor[extra]
    actual=np.any(current!=result,axis=2)
    if np.any(extra & (inside|locked|~guard)) or not respects_print(scan,guard,locked,actual):
        raise ValueError('Не подтверждена граница облачка.')
    return result,actual,dict(version=VERSION,regions=regions,changed=int(actual.sum()),
                              protected=int((fixed & ~fill_outside).sum()), exterior=int((extra&actual).sum()))


def speech_regions(scan,guard,locked,*,clipped=None):
    """Distinguish a closed white speech balloon from the rectangular text detector."""
    h,w=scan.shape
    if scan.dtype!=np.uint8 or scan.ndim!=2 or any(m.shape!=scan.shape or m.dtype!=np.bool_ for m in (guard,locked)):
        raise ValueError('Несовместимые маски печати.')
    inside=np.zeros_like(guard)
    outside=np.zeros_like(guard)
    count,boxes,stats,_=cv2.connectedComponentsWithStats(guard.astype('uint8'),connectivity=4)
    if count<=1:
        return inside,outside
    # Trace the paper on the complete page. Clipping it at the text rectangle
    # would invent a straight balloon edge right through adjacent artwork.
    total,labels,paper,_=cv2.connectedComponentsWithStats((scan>=212).astype('uint8'),connectivity=4)
    seen={}
    for i in range(1,count):
        x,y,bw,bh,area=map(int,stats[i])
        if area<1800 or area>.13*scan.size or area<.95*bw*bh:
            continue
        box=np.s_[y:y+bh,x:x+bw]
        region=boxes[box]==i
        sizes=np.bincount(labels[box][region],minlength=total)
        cover=np.zeros_like(region)
        letters=0
        clipped_bubble=False
        for j in np.flatnonzero(sizes>=max(400,area*.06)):
            if not j:
                continue
            u,v,a,b,n=map(int,paper[j])
            edges = (u==0)+(v==0)+(u+a==w)+(v+b==h)
            # A single clipped side is plausible for a balloon. Reject open
            # page borders and paper that continues beyond the local box.
            if sizes[j]<.25*n or n>=.21*scan.size:
                continue
            if edges and not (edges==1 and sizes[j]>=.72*n and sizes[j]>=.56*area
                              and a<=1.4*bw and b<=1.4*bh and n>=.44*a*b):
                continue
            if j not in seen:
                mask=(labels[v:v+b,u:u+a]==j).astype('uint8')
                cs,links=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
                solid=np.zeros_like(mask)
                holes=0
                for c,parent in zip(cs,links[0,:,3]):
                    if parent<0:
                        cv2.drawContours(solid,[c],-1,1,-1)
                        continue
                    cx,cy,cw,ch=cv2.boundingRect(c)
                    if 5<=ch<=b*.44 and 2<=cw<=a*.54 and 9<=cv2.contourArea(c)<=n*.048:
                        tile=scan[v+cy:v+cy+ch,u+cx:u+cx+cw]
                        if (tile<92).sum()>=4:
                            holes+=1
                seen[j]=(solid,holes)
            solid,holes=seen[j]
            if holes<(10 if edges else 5) or sizes[j]<.14*area:
                continue
            left,top,right,bottom=max(x,u),max(y,v),min(x+bw,u+a),min(y+bh,v+b)
            cover[top-y:bottom-y,left-x:right-x] |= solid[top-v:bottom-v,left-u:right-u]>0
            letters+=holes
            clipped_bubble |= bool(edges)
        if letters<8 or (cover & region).sum()<area*.49:
            continue
        protected=_spread(cover,2)
        inside[box] |= region & protected
        if not locked[box][region].any():
            outside[box] |= region & ~protected
            if clipped_bubble and clipped is not None:
                clipped[box] |= region & ~protected
    # Never release the ink of another letter, the edge of its stroke or a
    # translated/censored pixel. Only continuous halftone may be dark blue.
    minimum=cv2.erode(scan,np.ones((5,5),'uint8'))
    outside &= (scan>122) | ((scan>=83)&(minimum>=60))
    outside &= ~locked
    return inside,outside


def outside_colour(scan,current,donor,guard,locked):
    """Follow a coloured edge from outside an OCR box around its real white balloon."""
    clipped=np.zeros_like(guard)
    inside,exterior=speech_regions(scan,guard,locked,clipped=clipped)
    if not exterior.any():
        return inside,exterior
    raw=np.ptp(donor,axis=2)
    seed=~guard & (np.ptp(current,axis=2)>=12) & (cv2.absdiff(current,donor).max(axis=2)<=14)
    near=_spread(seed,4)
    possible=exterior & (np.ptp(current,axis=2)<=1) & (raw>=6)
    count,labels,st,_=cv2.connectedComponentsWithStats(possible.astype('uint8'),connectivity=4)
    contacts=np.bincount(labels[near & (raw>=13)],minlength=count)
    sizes=st[:,cv2.CC_STAT_AREA]
    vivid=np.bincount(labels[raw>=14],minlength=count)
    valid=(sizes>=32)&(vivid>=.38*sizes)&(contacts>=6)
    valid[0]=False
    fill=valid[labels]
    # A thin strip between the bubble and a strap can be enclosed on all
    # sides. It must be large, uniform in colour and touch the bubble contour.
    touch=np.bincount(labels[_spread(inside,2)],minlength=count)
    for i in np.flatnonzero((~valid)&(sizes>=240)&(vivid>.88*sizes)&(touch>=12)):
        if not i:
            continue
        x,y,w,h,area=map(int,st[i])
        box=np.s_[y:y+h,x:x+w]
        piece=(labels[box]==i)
        if area<.25*w*h or area>scan.size*.008:
            continue
        swatch=donor[box][piece].astype('f')
        pigment=swatch-swatch.mean(axis=1,keepdims=True)
        if np.percentile(np.linalg.norm(pigment-np.median(pigment,axis=0),axis=1),95)>22:
            continue
        ring=_spread(piece,2)&~piece
        if ((scan[box]>225)&ring).sum()>.57*ring.sum():
            continue
        fill[box]|=piece
    if clipped.any():
        eligible=possible & clipped & (raw>=12)
        for _ in range(2):
            _close_folds(scan,donor,eligible,fill)
    return inside,fill


def _close_folds(scan,donor,possible,fill):
    # A border-clipped balloon may hide several fingers behind one OCR
    # rectangle. Cross a thin pen stroke only when colour and angle agree
    # with a nearby, already supported fragment. Never use a new claim as
    # support in the same pass.
    h,w=scan.shape
    support=fill & possible
    nearby=_spread(support,12)
    total,ids,stats,_=cv2.connectedComponentsWithStats((possible&~fill).astype('uint8'),connectivity=4)
    joint=np.bincount(ids[nearby],minlength=total)
    for k in np.flatnonzero((stats[:,4]>=20)&(stats[:,4]<=scan.size*.002)&(joint>=10)):
        if not k:
            continue
        x,y,a,b,size=map(int,stats[k])
        if size<.12*a*b or max(a,b)>max(128,max(h,w)//15):
            continue
        area=np.s_[max(0,y-12):y+b+12,max(0,x-12):x+a+12]
        piece=ids[area]==k
        other=_spread(piece,12)&support[area]
        if other.sum()<12 or (scan[area][piece]>242).mean()>.55:
            continue
        def unit(pixels):
            u=pixels.astype('f')
            u-=u.mean(axis=1,keepdims=True)
            return u/np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1)
        pixels=donor[area][piece]
        if (np.ptp(pixels,axis=1)>=18).mean()<.8:
            continue
        vectors=unit(pixels)
        median=np.median(vectors,axis=0)
        if (vectors@median>.9).mean()<.90:
            continue
        witness=donor[area][other]
        matches=(unit(witness)@median>.95)&(np.ptp(witness,axis=1)>=18)
        if matches.sum()>=12 and matches.mean()>=.45:
            fill[area]|=piece


def respects_print(scan,guard,locked,diff):
    if np.any(diff & locked):
        return False
    dark=diff & guard & (scan<=122)
    if not (diff & guard).any():
        return True
    inside,outside=speech_regions(scan,guard,locked)
    return not np.any(dark & ~outside) and not np.any(diff & inside)
