"""Interrogate missing regions on the original. Select by topology, never by file or text."""
import cv2
import numpy as np

import materials
from .context_color import SKIN, CLOTH, panel_masks, skin_colour, smooth, norm


def disk(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(radius*2+1,)*2)


def propose(gray, labels, panels, lock):
    """Interior gaps touching both an anatomical surface and a garment."""
    size = max(3,round(min(gray.shape)*.005))
    cover = panel_masks(gray.shape,panels)
    picks = []
    for i,p in enumerate(panels,1):
        l,t,r,b = p['rect']
        if (r-l)*(b-t)<gray.size*.12:
            continue
        take = lambda x:x[t:b,l:r]
        kind,src = take(labels),take(gray)
        free = (kind==0)&(take(cover)==i)&~take(lock)
        core = cv2.erode((free & (src>57)).astype('uint8'),disk(size))
        count,ids,stats,_ = cv2.connectedComponentsWithStats(core)
        for label in range(1,count):
            x,y,w,h,area = map(int,stats[label])
            if not .002*gray.size<area<.09*gray.size or min(w,h)<size*4:
                continue
            if min(x,y,r-l-x-w,b-t-y-h)<size:
                continue
            pad = 4*size
            u,v = max(0,x-pad),max(0,y-pad)
            z,q = min(r-l,x+w+pad),min(b-t,y+h+pad)
            crop = np.s_[v:q,u:z]
            mask = ids[crop]==label
            dilation = cv2.dilate(mask.astype('uint8'),disk(pad))>0
            rim = dilation & ~mask
            skin = (kind[crop]==SKIN)&rim
            fabric = (kind[crop]==CLOTH)&rim
            score = min(skin.sum(),fabric.sum())/max(1,rim.sum())
            if score<.09:
                continue
            # Query an actual interior pixel, even for crescent-shaped regions.
            ys,xs = np.nonzero(mask)
            j = np.argmin((ys-np.median(ys))**2+(xs-np.median(xs))**2)
            centre = [int(l+u+xs[j]),int(t+v+ys[j])]
            fill = (cv2.dilate(mask.astype('uint8'),disk(size+2))>0)&free[crop]
            row = dict(panel=i,rect=[l+u,t+v,l+z,t+q],center=centre,
                       support=round(float(score),3),span=max(r-l,b-t))
            picks.append((row,fill,skin))
    return sorted(picks,key=lambda a:-a[0]['support'])[:2]


def inspect(gray, labels, panels, lock, donor, directory, stop, classify=None):
    if classify is None:
        classify = materials.classify
    from .context_color import ab
    rows = []
    ab_field = ab(donor[0])
    overrides = []
    for n,(row,fill,skin) in enumerate(propose(gray,labels,panels,lock)):
        l,t,r,b = row['rect']
        cut = np.s_[t:b,l:r]
        color = ab_field[cut]
        conf = donor[1][cut]
        valid = skin_colour(color)&(conf>.50)
        anchor = valid & skin
        if anchor.sum()<100 or (fill & valid).sum()<.55*fill.sum():
            continue
        row.update(answers=[],applied=0)
        rows.append(row)
        x,y = row['center']
        for scale in (.30,.47):
            if stop():
                raise InterruptedError('Material pass stopped')
            side = max(140,round(row['span']*scale))
            try:
                vote = classify(gray,x,y,side,directory/f'gap-{n}-{side}')
            except Exception as exc:
                row['error'] = str(exc)
                break
            row['answers'].append(dict(side=side,vote=vote))
            if vote!='skin':
                break
        if [a['vote'] for a in row['answers']]!=['skin','skin']:
            continue
        # Borrow the neighbouring surface's hue only. No person claim is inferred.
        target = np.median(color[anchor],axis=0)
        mid = np.median(color[fill&valid],axis=0)
        if np.linalg.norm(target-mid)>21:
            continue
        use = fill & (conf>.4)&(norm(color-mid)<23)&(gray[cut]>32)
        row.update(applied=int(use.sum()),target=target.tolist())
        labels[cut][use] = SKIN
        # Feather inside the candidate. Keep very small highlights neutral.
        alpha = smooth(use,1.8)*use
        overrides.append((cut,alpha,target+.42*(color-mid)))
    return rows,overrides
