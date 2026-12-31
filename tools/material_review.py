"""A reviewed colour-only second pass for a prop split by a seam or folds."""
import cv2
import numpy as np

import book_quality as qa
from mip import fix_patch as fx, quality_patch as qp
from mip.cloth_book import ensure

VERSION = 'material-review/1'


def _read_pair(scan, rgb, area, segment):
    """Vote on the whole visible piece, independently of the permitted edit box."""
    (x,y),(l,t,r,b) = fx.anchors(area, scan.shape)
    ensure((r-l)*(b-t) <= .25*scan.size, 'Слишком широкий поиск предмета.')
    pad = min(320,round(max(r-l,b-t)*.36)+10)
    u,v = max(0,l-pad),max(0,t-pad)
    sl = np.s_[v:b+pad,u:r+pad]
    at = (x-u,y-v)
    bounds = (l-u,t-v,r-u,b-v)

    def one(image):
        part, proof = segment(image[sl],at,bounds)
        ensure(part.shape==scan[sl].shape and part.dtype==np.bool_ and part[at[1],at[0]],
               'Выбранная точка вне предмета.')
        mask = np.zeros_like(scan,bool)
        mask[sl] = part
        return mask,proof

    first,a = one(scan)
    second,c = one(rgb)
    overlap = float((first & second).sum())/int((first | second).sum())
    return first,second,dict(scan=a,print=c,overlap=round(overlap,4))


def _strong(info,score,vote,overlap):
    return (info['overlap']>overlap and
            min(info[k]['score'] for k in ('scan','print'))>score and
            min(info[k]['agreement'] for k in ('scan','print'))>vote)


def _connected(mask,x,y,sx,sy):
    _,labels = cv2.connectedComponents(mask.astype('uint8'),connectivity=8)
    return labels[y,x]!=0 and labels[y,x]==labels[sy,sx]


def propose(view,current,scan,guard,locked,note,area,*,extra=None,segment=qp._segment):
    """Local draft with the original brightness. No file writes or remote analysis."""
    ensure(view in ('Original','Remake') and note['view'] in (view,'both')
           and note['kind']=='object' and note['issue'] in ('material','wrong_tone'),
           'Повторная сверка тона предназначена для предмета.')
    ensure(scan.ndim==2 and scan.dtype==current.dtype==np.uint8
           and current.shape==scan.shape+(3,) and guard.shape==scan.shape==locked.shape
           and guard.dtype==locked.dtype==np.bool_, 'Несовместимые слои.')
    frozen = guard | locked
    (x,y),box,code,point,reference = qp.anchor(note,current,frozen)
    l,t,r,b = box
    sx,sy = point
    (ax,ay),(al,at,ar,ab) = fx.anchors(area,scan.shape)
    ensure((ax,ay)==(x,y),'Первая точка должна совпадать с ошибкой.')
    gray,colour,proof = _read_pair(scan,current,area,segment)
    ensure(_strong(proof,.85,.64,.79),'Недостаточное совпадение контуров предмета.')
    if al<=sx<ar and at<=sy<ab:
        ensure(_connected(gray,x,y,sx,sy) and _connected(colour,x,y,sx,sy),
               'Обе маски должны подтверждать образец внутри рамки поиска.')
    pos = np.s_[t:b,l:r]
    main,support = (gray,colour) if view=='Original' else (colour,gray)
    region = main[pos] & (cv2.dilate(support.astype('uint8'),np.ones((7,7),'uint8'))[pos]>0)
    if extra is not None:
        (ex,ey),_ = fx.anchors(extra,scan.shape)
        ensure((x,y)!=(ex,ey) and l<=ex<r and t<=ey<b and _connected(colour,x,y,ex,ey),
               'Второй ориентир должен находиться на том же предмете.')
        lower,upper,second = _read_pair(scan,current,extra,segment)
        ensure(_strong(second,.80,.49,.82) and _connected(lower,x,y,ex,ey)
               and _connected(upper,x,y,ex,ey),
               'Независимые маски не подтверждают один предмет.')
        # Only pixels supported by the first colour mask AND both additional masks.
        extension = lower[pos] & upper[pos] & colour[pos]
        ensure((extension & ~region).sum() <= .12*region.sum(), 'Слишком большое расширение.')
        region |= extension
        proof.update(extra=second,second_point=[ex,ey])
    safe = np.zeros_like(guard)
    safe[pos] = region & ~frozen[pos]
    if view=='Original':
        safe &= scan>32
    source = current[pos]
    luma = cv2.cvtColor(source.astype('f'),cv2.COLOR_RGB2GRAY)
    safe[pos] &= luma>30
    chosen = safe[pos]
    ensure(safe[y,x] and chosen.sum()>=max(64,.10*region.size)
           and chosen.sum()>=.78*region.sum(), 'Мало видимой поверхности.')
    target = np.float32(list(bytes.fromhex(code[1:])))
    weights = np.float32([.299,.587,.114])
    mid = target @ weights
    levels = luma[chosen]
    paint = np.rint(fx._pigment(levels,mid,target)).clip(0,255).astype('uint8')
    error = float(np.max(np.abs(paint@weights-levels)))
    ensure(error<1., 'Изменилась светлота поверхности.')

    def chroma_distance(values):
        delta = values.astype('f')-levels[:,None]-(target-mid)
        return float(np.median(np.linalg.norm(delta,axis=1)))

    before,after = chroma_distance(source[chosen]),chroma_distance(paint)
    ensure(after+12<before, 'Сдвиг оттенка не подтверждён.')
    output = current.copy()
    output[safe] = paint
    diff = (current!=output).any(2)
    ensure(not (diff & ~safe).any() and diff.sum()>=48, 'Нарушена область исправления.')
    proof.update(version=VERSION,view=view,box=list(box),color=code,measured=reference,source_point=point,
                 point=[x,y],basis='sample',area=int(chosen.sum()),changed=int(diff.sum()),
                 before_chroma=round(before,2),after_chroma=round(after,2),
                 render=dict(method='pigment only',anchor=float(mid),error=round(error,3)))
    return output,diff,proof


def check(view,current,scan,guard,locked,note,area,item,memory,*,provider,cache,extra=None):
    """Require the page plan, current pins and independent approval before returning a patch."""
    ensure(provider and not item.get('cover') and note['kind']=='object'
           and not qa.consistent(note,item,memory), 'Нужна привязка предмета к книге.')
    proposed,diff,proof = propose(view,current,scan,guard,locked,note,area,extra=extra)
    answer = qa.verify_patch(provider,cache,scan,current,proposed,item,note,proof)
    ok = qa.accepted(answer)
    record = dict(view=view,correction=note,area=area,extra=extra,proof=proof,
                  state='accepted' if ok else 'review',verification=answer,
                  why=answer.get('reason','Требуется проверка.'))
    if not ok:
        return current,np.zeros_like(guard),record
    return proposed,diff,record
