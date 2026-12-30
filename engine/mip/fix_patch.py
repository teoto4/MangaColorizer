"""Experimental MOSS retouching on a fixed scan grid. No file writes or CLI calls."""
import cv2
import numpy as np

from . import ink_color
from .moss_native import full_geometry

VERSION='fix-patch/1'


def _validate(shape,rect):
    h,w=shape[:2]
    if (not isinstance(rect,(list,tuple)) or len(rect)!=4 or any(type(n) is not int for n in rect)):
        raise ValueError('Некорректная рамка.')
    l,t,r,b=rect
    if not (0<=l<r<=w and 0<=t<b<=h):
        raise ValueError('Рамка выходит за страницу.')


def bounds(shape,rect,context=0):
    """The write window and the readable neighbourhood are deliberately independent."""
    _validate(shape,rect)
    if type(context) is not int or not 0<=context<=512:
        raise ValueError('Некорректная величина отступа.')
    h,w=shape[:2]
    l,t,r,b=rect
    left,top=max(0,l-context),max(0,t-context)
    right,bottom=min(w,r+context),min(h,b+context)
    if context:
        # Near a page corner the missing margin comes from the opposite side.
        left,top=max(0,min(left,right-320)),max(0,min(top,bottom-320))
        right,bottom=min(w,max(right,left+320)),min(h,max(bottom,top+320))
    full_geometry(right-left,bottom-top)
    return (left,top,right,bottom),(l-left,t-top,r-left,b-top)


def rectangle(a,box):
    l,t,r,b=box
    return a[t:b,l:r]


def anchors(answer,shape):
    """The model addresses the user's rectangle, not the page. A close crop can be mostly object."""
    h,w=shape[:2]
    point,box=answer['point_2d'],answer['bbox_2d']
    if (len(point)!=2 or len(box)!=4 or
            not all(type(z) is int and 0<=z<=1000 for z in point+box)):
        raise ValueError('Неверные координаты объекта.')
    l,t,r,b=[round(z*d/1000) for z,d in zip(box,[w,h,w,h])]
    x,y=[min(d-1,round(z*d/1000)) for z,d in zip(point,[w,h])]
    if not (l<=x<r and t<=y<b and min(r-l,b-t)>3):
        raise ValueError('Ориентир не попал в найденную область.')
    return (x,y),(l,t,r,b)


def proposals(image,point,box):
    """Sample SAM both ways. Thin objects often occupy only a small fraction of their box."""
    import object_mask as om
    h,w=image.shape[:2]
    x,y=point
    l,t,r,b=box
    encode=om.encode(om.init('encoder',False),image)
    decoder=om.init('decoder',False)
    results=[]
    for mode,pts,labels in [('seed',[[x,y],[0,0]],[1,-1]),('box',[[l,t],[r,b]],[2,3])]:
        z,scores=om.decode(decoder,encode,[pts],[labels],(h,w))
        for plane,sc in zip(z.reshape(-1,256,256),scores.ravel()):
            mask=cv2.resize(plane,(w,h))>0
            area=int(mask.sum())
            if not np.isfinite(sc) or not mask[y,x] or area<16:
                continue
            inside=int(mask[t:b,l:r].sum())
            if inside<.47*area or inside<.018*(b-t)*(r-l):
                continue
            ml,mt,mw,mh=cv2.boundingRect(mask.astype('uint8'))
            common=max(0,min(r,ml+mw)-max(l,ml))*max(0,min(b,mt+mh)-max(t,mt))
            span=common/max(1,mw*mh+(r-l)*(b-t)-common)
            quality=float(sc)+.29*span+.20*inside/area
            results.append((mask,quality,mode,float(sc)))
    return results


def pick(choices,point):
    if not choices:
        raise ValueError('Модель не нашла надёжных границ внутри рамки.')
    x,y=point
    candidates=[]
    for mask,quality,mode,score in choices:
        if not mask[y,x]:
            continue
        compatible=[]
        for other,_,_,_ in choices:
            compatible.append(float((mask&other).sum())/max(1,int((mask|other).sum())))
        vote=float(np.median(compatible))
        candidates.append((quality+.23*vote,mask,mode,score,vote))
    if not candidates:
        raise ValueError('Нужна точка внутри объекта.')
    _,mask,mode,score,vote=max(candidates,key=lambda x:x[0])
    if score<.48:
        raise ValueError('Недостаточная уверенность сегментации.')
    return mask,dict(method=mode,score=round(score,4),agreement=round(vote,4))


def silhouette(rgb,answer):
    point,box=anchors(answer,rgb.shape)
    mask,info=pick(proposals(rgb,point,box),point)
    return mask,dict(info,point=list(point),box=list(box))


def align(gray,donor):
    import registration
    before=registration.match_score(gray,donor)
    if before<.045:
        raise ValueError('У фрагмента слишком мало общих линий с этой версией.')
    candidate=registration.register(gray,donor,local=True)
    after=registration.match_score(gray,candidate)
    use=after>before+.004
    return (candidate if use else donor),dict(before=before,candidate=after,aligned=use)


def prepare(view,scan,current,donor,guard,*,direct=False):
    """Compute one candidate without touching the actual page."""
    if (scan.dtype!=np.uint8 or scan.ndim!=2 or donor.shape!=scan.shape+(3,) or
            current.shape!=donor.shape or guard.shape!=scan.shape or guard.dtype!=np.bool_ or
            current.dtype!=np.uint8 or donor.dtype!=np.uint8):
        raise ValueError('Нужны одинаковые сетки исходника, версии, результата и защиты.')
    if view=='Original':
        # A crop can have matching silhouettes and displaced fine strokes.
        # Keep the normal transfer threshold and only warp the donor, never the scan.
        import registration
        initial=registration.match_score(scan,donor)
        if initial<.25:
            size=tuple(max(1,d//4) for d in scan.shape[::-1])
            coarse=registration.match_score(cv2.resize(scan,size,interpolation=cv2.INTER_AREA),
                                            cv2.resize(donor,size,interpolation=cv2.INTER_AREA))
            if initial<.08 or coarse<.27:
                raise ValueError('Вырезка не совпадает с исходным рисунком.')
            donor,_=align(scan,donor)
        out,_,info=ink_color.transfer(scan,donor,guard,continuity=False)
        info.update(initial=initial,prealigned=initial<.25)
    elif view=='Remake':
        if direct:
            out,info=donor.copy(),dict(aligned=False)
        else:
            out,info=align(cv2.cvtColor(current,cv2.COLOR_RGB2GRAY),donor)
    else:
        raise ValueError('Неизвестный вид издания.')
    return out,info


def composite(current,proposal,guard,mask=None):
    """Limit all changes to the chosen object, including the edge of a cropped selection."""
    if (current.dtype!=np.uint8 or proposal.dtype!=np.uint8 or current.ndim!=3
            or current.shape[-1]!=3 or current.shape!=proposal.shape
            or guard.dtype!=np.bool_ or current.shape[:2]!=guard.shape
            or mask is not None and (mask.dtype!=np.bool_ or mask.shape!=guard.shape)):
        raise ValueError('Не совпадает размер области.')
    if mask is None:
        out=proposal.copy()
        out[guard]=current[guard]
        return out
    keep=mask&~guard
    if not keep.any():
        raise ValueError('Разрешённая область пуста.')
    distance=cv2.distanceTransform(np.pad(keep.astype('uint8'),1),cv2.DIST_L2,5)[1:-1,1:-1]
    feather=np.clip(distance/2.5,0,1)
    edge=cv2.distanceTransform(np.pad(np.ones_like(guard,'uint8'),1),cv2.DIST_L2,3)[1:-1,1:-1]
    weight=np.minimum(feather,np.clip((edge-1)/5,0,1))[:,:,None]
    out=np.rint(current*(1-weight)+proposal*weight).clip(0,255).astype('uint8')
    if ((out!=current).any(2)&~keep).any():
        raise ValueError('Изменение оказалось за границей.')
    return out


def paste(page,rect,patch,guard):
    _validate(page.shape,rect)
    old=rectangle(page,rect)
    if (guard.shape!=page.shape[:2] or guard.dtype!=np.bool_ or old.shape!=patch.shape or
            patch.dtype!=np.uint8 or page.dtype!=np.uint8 or page.ndim!=3):
        raise ValueError('Вырезка не совпадает с исходной областью.')
    if ((old!=patch).any(2)&rectangle(guard,rect)).any():
        raise ValueError('Изменение в защищённом тексте.')
    out=page.copy()
    rectangle(out,rect)[:]=patch
    return out


def pinned_colors(answer,swatches):
    def key(s):
        return ' '.join(s.casefold().split())
    if key(answer['owner']) in ('scene','unknown',''):
        return set()
    return {p['color'].lower().removeprefix('#') for p in swatches
            if p.get('owner') and p.get('part') and key(p['owner'])==key(answer['owner'])
            and key(p['part'])==key(answer['part']) and p.get('kind')==answer['kind']}


def resolve_color(text,answer,edits,view,swatches=()):
    """Trust explicit pigment first. Never promote an AI guess to a confirmed swatch."""
    import re
    def key(s):
        return ' '.join(s.casefold().split())
    explicit=set(v.lower() for v in re.findall(r'#([a-fA-F0-9]{6})\b',text))
    if len(explicit)>1:
        raise ValueError('Укажите один целевой HEX для одной детали.')
    if explicit:
        return explicit.pop(),'user'
    choice=answer['color'].lower()
    if not re.fullmatch(r'#[0-9a-f]{6}',choice):
        raise ValueError('Нужен цвет детали.')
    basis=answer['palette_basis']
    def norm(s):
        return s.lower().removeprefix('#')
    bases={norm(e['color']) for e in edits
           if e.get('view')==view and e.get('strength')==1 and e.get('owner') and e.get('part')
           and key(e['owner'])==key(answer['owner']) and key(e['part'])==key(answer['part'])
           and e.get('kind')==answer['kind'] and re.fullmatch('#?[a-fA-F0-9]{6}',e.get('color',''))}
    if basis=='user':
        return choice[1:],'user'
    pins=pinned_colors(answer,swatches)
    if pins:
        if len(pins)!=1 or not re.fullmatch('[a-f0-9]{6}',next(iter(pins))):
            raise ValueError('У этой вещи несколько закреплённых цветов. Уточните оттенок.')
        return pins.pop(),'pinned'
    if basis=='confirmed':
        if len(bases)!=1 or key(answer['owner']) in ('scene','unknown'):
            raise ValueError('Нет единственного подтверждённого оттенка для этой вещи. Укажите HEX.')
        return bases.pop(),'confirmed'
    if basis not in ('inferred','visible','plan'):
        raise ValueError('Неизвестный источник цвета.')
    return choice[1:],basis


def reference(scan,rgb,mask,hexcode):
    """Same-grid RGB context. Guide the colour of the target without copying the error."""
    import re
    if (scan.dtype!=np.uint8 or scan.ndim!=2 or rgb.shape!=scan.shape+(3,)
            or rgb.dtype!=np.uint8 or mask.dtype!=np.bool_ or mask.shape!=scan.shape
            or not mask.any() or not re.fullmatch('[a-fA-F0-9]{6}',hexcode)):
        raise ValueError('Некорректная цветовая подсказка.')
    # The ink stays in source coordinates. Keep the current edition's surroundings in RGB.
    hint=rgb.copy()
    goal=np.float32(list(bytes.fromhex(hexcode)))
    mid=float(goal @ np.float32([.299,.587,.114]))
    levels=scan[mask].astype('f')
    center=float(np.median(levels))
    chroma=(goal-mid)[None,None,:]
    value=np.clip(.72*mid+.28*center+(levels-center)*.85,0,255)
    value=np.where(levels<32,np.minimum(levels,value),value)
    paint=ink_color._gamut(value[:,None],chroma*.88)[:,0]
    hint[mask]=paint
    return hint


def _edge_colour(rgb,mask,protected):
    """Recover a thin rim only when the old colour is distinctive and continuous."""
    none=np.zeros_like(mask)
    if mask.sum()<100:
        return none
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    hue,sat,bright=(x.astype('f') for x in cv2.split(hsv))
    # A pale shirt often ends one pixel before a dark ink stroke. Limit the
    # recovery to neutral pixels on the inside of that stroke or tiny holes.
    if np.median(sat[mask])<35 and np.median(bright[mask])>138:
        light=(sat<=42)&(bright>=122)&~protected
        edge=cv2.dilate(mask.astype('uint8'),np.ones((3,3),'uint8'))>0
        rim=cv2.dilate((bright<88).astype('uint8'),np.ones((3,3),'uint8'))>0
        enclosed=cv2.boxFilter(mask.astype('f'),-1,(5,5))>.86
        more=light&~mask&edge&(rim|enclosed)
        # A one-pixel rim represents a larger fraction of a small object.
        fraction=np.clip(4.5/np.sqrt(mask.sum()),.04,.10)
        if more.sum()>fraction*mask.sum():
            return light&mask
        return (light&mask)|more
    strong=(sat>=72)&(bright>=42)
    seed=mask&strong
    if seed.sum()<.63*mask.sum():
        return none
    vector=np.exp((np.pi*1j/90)*hue[seed]).mean()
    if abs(vector)<.94:
        return none
    center=np.angle(vector)*90/np.pi
    close=(np.abs((hue-center+90)%180-90)<10)&strong&~protected
    close&=sat>=.56*np.median(sat[seed])
    if (mask&close).sum()<mask.sum()*.62:
        return none
    steps=max(2,min(8,round(np.sqrt(mask.sum())*.05)))
    kernel=np.ones((3,3),np.uint8)
    region=mask&close
    for _ in range(steps):
        region=(cv2.dilate(region.astype('uint8'),kernel)>0)&close
    more=region&~mask
    surround=(cv2.dilate(mask.astype('uint8'),kernel,iterations=steps+3)>0)&~mask
    if more.sum()>.08*mask.sum() or (surround&close).sum()>.22*surround.sum():
        return mask&close
    return region


def _pigment(luma,mid,goal):
    """Anchor a midtone, letting shadows go to black and highlights go to white."""
    low=luma[...,None]/max(1.,mid)
    high=(255.-luma[...,None])/max(1.,255.-mid)
    return np.where((luma<mid)[...,None],low*goal,255.-high*(255.-goal))


def finish(view,current,scan,protected,mask,hexcode,proposal=None,strength=1.):
    """Shade a material in the page palette. No donor means a pigment-only preview."""
    import re
    if (view not in ('Original','Remake') or current.ndim!=3 or current.dtype!=np.uint8
            or current.shape!=scan.shape+(3,) or scan.dtype!=np.uint8 or scan.ndim!=2
            or mask.shape!=scan.shape or protected.shape!=scan.shape or mask.dtype!=np.bool_
            or protected.dtype!=np.bool_ or type(strength) not in (int,float) or not 0<strength<=1
            or not re.fullmatch('[a-fA-F0-9]{6}',hexcode)
            or proposal is not None and (proposal.shape!=current.shape or proposal.dtype!=np.uint8)):
        raise ValueError('Неверные данные для локальной правки.')
    goal=np.float32(list(bytes.fromhex(hexcode)))
    mid=float(np.clip(goal @ np.float32([.299,.587,.114]),14,241))
    old=cv2.cvtColor(current.astype('f'),cv2.COLOR_RGB2GRAY)
    # A black area on a screentoned scan can already carry a strong wrong
    # pigment in the edition. Preserve its luminance, not its wrong chroma.
    ink=(old<=15)
    uniform=_edge_colour(current,mask&~protected,protected)
    material=mask|uniform
    active=material&~protected&~ink
    if active.sum()<16:
        raise ValueError('Не удалось отделить материал от линий и текста.')
    core=cv2.erode(active.astype('uint8'),np.ones((3,3),'uint8'))>0
    if core.sum()<16:
        core=active
    src=current if proposal is None else proposal
    new=cv2.cvtColor(src.astype('f'),cv2.COLOR_RGB2GRAY)
    if proposal is None:
        light=old
    elif view=='Original':
        # Borrow the low frequencies of the lighting. Keep source hatching in place.
        light=old+.75*cv2.GaussianBlur(new-old,(0,0),1.85)
    else:
        light=.84*new+.16*old
    pivot=float(np.clip(np.median(light[core]),6,249))
    # Compress only the side without sufficient headroom. Keep the outline and highlights.
    lows=min(1.,mid/pivot)*.82
    highs=min(1.,(255-mid)/(255-pivot))
    value=mid+np.minimum(light-pivot,0)*lows+np.maximum(light-pivot,0)*highs
    value=np.clip(value,0,255)
    if view=='Original':
        value=np.where(scan<=20,old,value)
    paint=_pigment(value,mid,goal)
    if proposal is not None:
        # Keep small coloured variations from MOSS, rejecting its overall cast.
        chroma=src.astype('f')-new[...,None]
        variation=chroma-np.median(chroma[core],axis=0)
        limit=np.clip(value*.075,1.,10.)
        paint+=np.clip(variation*.34,-limit[...,None],limit[...,None])
    candidate=np.clip(np.rint(paint),0,255).astype('uint8')
    candidate[ink]=current[ink]
    mixed=composite(current,candidate,protected,material)
    # Anti-aliasing over the same old pigment can leave a coloured halo.
    inner=uniform&active
    inner[:5,:]=inner[-5:,:]=inner[:,:5]=inner[:,-5:]=False
    mixed[inner]=candidate[inner]
    out=np.rint(current.astype('f')+strength*(mixed.astype('f')-current)).astype('uint8')
    changed=(out!=current).any(2)
    if not changed.any() or (changed&~active).any():
        raise ValueError('Внутри маски нет безопасной правки.')
    return out,active,dict(pivot=round(pivot,2),tone=round(mid,2),pixels=int(changed.sum()),
                           edge_pixels=int((active&~mask).sum()))
