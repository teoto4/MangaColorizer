"""Conservative, colour-only proposals for the book inspector. No file or network IO."""
import re
import cv2
import numpy as np
from . import fix_patch as fx, ink_guard

VERSION = 'reading-patch/6'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _sample(rgb,x,y,guard,step=5):
    h,w = guard.shape
    require(0<=x<w and 0<=y<h and not guard[y,x], 'Точка недоступна или попала в текст.')
    window = np.s_[max(0,y-step):y+step+1,max(0,x-step):x+step+1]
    samples = rgb[window][~guard[window]]
    require(len(samples)>=12,'Слишком мало контрольных пикселей.')
    return np.median(samples,axis=0).astype('f')


def _hex(value):
    return '#'+bytes(np.rint(value).clip(0,255).astype('uint8')).hex().upper()


def _distance(a,b):
    return float(np.linalg.norm(a.astype('f')-b.astype('f')))


def anchor(note, current, guard, *, reclassified=False, peer=None):
    """Measure a patch on an actual page, never convert a colour word into a hard RGB target."""
    require(note['issue'] in ('missed','wrong_tone','material','wardrobe') and
            note['certainty']=='high' and note['evidence'].strip() and note['target'].strip(),
            'Нужна проверка материала или формы.')
    require(re.fullmatch(r'#[a-fA-F0-9]{6}',note['color']),'Нет опорного цвета.')
    expected = np.float32(list(bytes.fromhex(note['color'][1:])))
    (x,y),box = fx.anchors(note,guard.shape)
    l,t,r,b = box
    h,w = guard.shape
    require(64 <= (r-l)*(b-t) <= .15*w*h,'Изменение не локальное.')
    point = note['sample_2d']
    ref = _sample(current,x,y,guard)
    if peer:
        require(not point and not reclassified and note['issue']!='wardrobe'
                and peer['reply']['match']=='same' and peer['reply']['light']=='compatible',
                'Не подтверждён внешний образец.')
        sample = np.float32(list(bytes.fromhex(peer['measured'][1:])))
        # The independent colour check has already compared both adjacent
        # views to the suggested hue. The actual midtone owns the target.
        expected = sample
        pos = peer['point']
    elif reclassified and not point:
        # A unique, short-lived material may have no other occurrence. A
        # separate reader must confirm its identity from the original page.
        require(note['issue']=='material' and (r-l)*(b-t)<=.05*w*h,
                'Слишком большая область для смены временного материала.')
        sample = expected
        pos = []
    else:
        require(len(point)==2 and all(type(n) is int and 0<=n<=1000 for n in point),
                'Не найден второй видимый фрагмент того же материала.')
        sx,sy = [min(d-1,round(n*d/1000)) for d,n in zip((w,h),point)]
        require(not (l-5 <= sx < r+5 and t-5 <= sy < b+5),'Образец находится в зоне ошибки.')
        sample = _sample(current,sx,sy,guard)
        pos = [sx,sy]
    require(_distance(sample,expected)<=50,'Цвет образца расходится с подсказкой.')
    require(_distance(sample,ref)>25 and _distance(expected,ref)>22,
            'Сдвиг не отличим от обычного освещения.')
    # A mere change in exposure is not evidence that a different pigment is needed.
    require(_distance(sample-sample.mean(),ref-ref.mean())>=14,'Различается только свет.')
    if note['issue']=='missed':
        require(np.ptp(ref)<.72*np.ptp(sample),'Не подтверждена потеря цвета.')
    return (x,y),box,_hex(.75*sample+.25*expected),pos,_hex(sample)


def _segment(image,point,box):
    return fx.pick(fx.proposals(image,point,box),point)


def printed_island(current,scan,guard,locked,note,segment=_segment):
    """A closed patch of uncoloured screentone behind a title, never the glyphs.

    The printed rectangle may contain real line art. Require matching screentone
    on an unobstructed part of the same object and agreement of both object masks.
    """
    require(note['issue']=='missed' and note['sample_2d'] and note['kind'] in
            ('skin','hair','clothing','object'),'Нужен образец того же материала вне печати.')
    frozen=ink_guard.permanent(scan,guard,locked)|ink_guard.speech_regions(scan,guard,locked)[0]
    (x,y),box,_,sample,_=anchor(note,current,frozen)
    l,t,r,b=box
    sx,sy=sample
    require(guard[y,x] and 0<l<r<scan.shape[1] and 0<t<b<scan.shape[0]
            and (r-l)*(b-t)<=.025*scan.size,'Нужен небольшой участок под печатью.')
    require(4<=sx<scan.shape[1]-4 and 4<=sy<scan.shape[0]-4,'Образец у края.')
    ref=np.s_[sy-4:sy+5,sx-4:sx+5]
    require(not guard[ref].any() and np.ptp(scan[ref])<=28 and
            np.ptp(np.median(current[ref],axis=(0,1)))>=25,'Неустойчивый образец под печатью.')
    sl=np.s_[t:b,l:r]
    mid=(scan[sl]>122)&(scan[sl]<=215)&guard[sl]&~frozen[sl]
    mid &= (np.ptp(current[sl],axis=2)<=1)&(current[sl][:,:,0]==scan[sl])
    _,labels,stats,_=cv2.connectedComponentsWithStats(mid.astype('uint8'),connectivity=4)
    idx=labels[y-t,x-l]
    u,v,w,h,area=stats[idx]
    require(idx and u>0 and v>0 and u+w<r-l and v+h<b-t and area>=96 and
            area>=.20*w*h,'Область уходит за границу или похожа на тонкий штрих.')
    island=labels==idx
    rim=cv2.dilate(island.astype('uint8'),np.ones((3,3),'uint8'))>0
    require(guard[sl][rim].all() and not locked[sl][rim].any() and
            abs(float(np.median(scan[sl][island]))-float(np.median(scan[ref])))<=10,
            'Не совпадает растр образца или область задевает перевод.')
    # Keep everything except the one evidenced component protected.
    protect=guard.copy()
    protect[sl]&=~island
    out,diff,proof=propose('Original',current,scan,protect,note,segment=segment)
    require(proof['overlap']>=.90 and min(proof[k]['score'] for k in ('scan','print'))>=.85
            and diff.sum()>=.88*area and not (diff & (protect|~guard|frozen)).any(),
            'Неполное совпадение контура под печатью.')
    # A hard on/off switch at the ink threshold leaves isolated grey dots
    # in screened shadows. Ease in pigment from the protected luminance.
    weight=np.clip((scan[diff].astype('f')-122)/21,0,1)[:,None]
    out[diff]=np.rint((1-weight)*current[diff]+weight*out[diff]).astype('uint8')
    diff=np.any(out!=current,axis=2)
    require(diff.sum()>=.88*area,'Слишком много чернил в тени.')
    measured=np.float32(list(bytes.fromhex(proof['measured'][1:])))
    distance=_distance(np.median(out[diff],axis=0),measured)
    require(distance+12<proof['before_distance'],'Недостаточное подтверждение оттенка.')
    proof.update(print_island=int(area),changed=int(diff.sum()),after_distance=round(distance,2))
    return out,diff,proof


def _screened_skin(view,gray,pic,bounds,scan_mask,colour_mask,at,color):
    """Where the two views differ at a narrow light stroke, preserve the printed shading."""
    ellipse=lambda size:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))
    joined=cv2.morphologyEx(colour_mask.astype('uint8'),cv2.MORPH_CLOSE,ellipse(9))>0
    candidate=joined & bounds
    y,x=at[1],at[0]
    require(candidate[y,x] and candidate.sum()>=.94*joined.sum() and
            joined.sum()<=1.09*colour_mask.sum() and
            (scan_mask & colour_mask).sum()>=.84*scan_mask.sum(),
            'Форма участка не подтверждена обоими изображениями.')
    blur=cv2.GaussianBlur(gray,(5,5),.75)
    paper=float(np.median(blur[scan_mask & colour_mask]))
    require(paper>208,'Исходный участок недостаточно светлый.')
    region=cv2.morphologyEx((candidate & (blur>=round(.52*paper))).astype('uint8'),
                            cv2.MORPH_OPEN,ellipse(11))
    _,labels=cv2.connectedComponents(region,connectivity=4)
    require(labels[y,x]>0,'Нет непрерывной области внутри границы.')
    shape=(labels==labels[y,x]).astype('uint8')
    contours,_=cv2.findContours(shape,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(shape,contours,-1,1,-1)
    source=cv2.cvtColor(pic.astype('f'),cv2.COLOR_RGB2GRAY)
    safe=candidate & (shape>0) & ((gray>32) if view=='Original' else (source>8))
    core=cv2.erode(candidate.astype('uint8'),np.ones((3,3),'uint8'))>0
    require(safe[y,x] and safe.sum()>=.81*candidate.sum() and core.sum()>80 and
            (safe&scan_mask).sum()>=.86*scan_mask.sum(),'Не удаётся отделить кромку от тени.')
    goal=np.float32(list(bytes.fromhex(color[1:])))
    pivot=float(np.median(source[core]))
    mid=float(goal @ np.float32([.299,.587,.114]))
    require(20<pivot<mid-50,'Яркость не подтверждает замену тёмной ткани.')
    delta=source-pivot
    light=mid+np.minimum(delta,0)*1.03+np.maximum(delta,0)*min(.88,(255.-mid)/(255.-pivot))
    shade=np.rint(fx._pigment(np.clip(light,0,255),mid,goal)).clip(0,255).astype('uint8')
    weight=cv2.GaussianBlur(safe.astype('f'),(3,3),.62)[safe,None]
    out=pic.copy()
    out[safe]=np.rint(shade[safe]*weight+pic[safe]*(1.-weight)).astype('uint8')
    return out,safe,dict(method='screened shadow',pivot=round(pivot,2),tone=round(mid,2))


def propose(view,current,scan,guard,note,segment=_segment,*,reclassified=False,peer=None):
    """Require two segmentations and a second colour sample. Return a local draft only."""
    require(note['view'] in (view,'both') and view in ('Original','Remake'),'Другая версия страницы.')
    require(current.shape==scan.shape+(3,) and guard.shape==scan.shape and guard.dtype==np.bool_,
            'Разные размеры слоёв.')
    (x,y),box,color,sample,measured = anchor(note,current,guard,reclassified=reclassified,peer=peer)
    l,t,r,b = box
    pad = min(320,round(max(r-l,b-t)*.36)+10)
    u,v = max(0,l-pad),max(0,t-pad)
    sl = np.s_[v:b+pad,u:r+pad]
    at = (x-u,y-v)
    bounds = (l-u,t-v,r-u,b-v)
    gray = scan[sl]
    pic = current[sl]
    mask1,a = segment(gray,at,bounds)
    mask2,c = segment(pic,at,bounds)
    overlap = float(np.sum(mask1 & mask2))/max(1,int(np.sum(mask1 | mask2)))
    if not sample:
        require(overlap>.80 and min(a['score'],c['score'])>.85,'Недостаточно точная граница следа.')
    require(min(a['score'],c['score'])>=.76 and min(a['agreement'],c['agreement'])>=.32 and overlap>=.65,
            'Граница на скане расходится с цветной версией.')
    allowed = np.zeros_like(gray,dtype=bool)
    allowed[t-v:b-v,l-u:r-u] = True
    bounds = allowed & ~guard[sl]
    if view=='Original':
        allowed &= gray > 32
    gray_now = cv2.cvtColor(pic,cv2.COLOR_RGB2GRAY)
    allowed &= ~guard[sl] & (gray_now>30)
    # Original follows the scan. A pixel more than two pixels away from the second
    # silhouette is never added just because the adviser gave a large rectangle.
    first,second = (mask1,mask2) if view=='Original' else (mask2,mask1)
    material = first & (cv2.dilate(second.astype('uint8'),np.ones((5,5),'uint8'))>0)
    area = int(np.sum(material & allowed))
    # Ink inside a verified small accessory is not a spill. Count the
    # geometry before excluding dark pixels, paint only the safe subset.
    inner=material & bounds
    position=allowed[at[1],at[0]]
    coverage=area
    small_peer = (peer and note['kind'] in ('metal','object') and max(r-l,b-t)<=128)
    if small_peer:
        coverage=int(inner.sum())
        position=bounds[at[1],at[0]]
        area=int(np.sum(inner & (gray_now>16)))
    require(material[at[1],at[0]] and position and area>=64 and
            area>=.12*(r-l)*(b-t) and coverage>=.78*material.sum(),
            'Слишком большой захват соседей или защищённой области.')
    safe = allowed & material
    if small_peer:
        # A small inset and its shiny rim may be one segment. Keep the
        # component of the old pigment around the point and exclude the rim.
        center = _sample(current,x,y,guard,step=3)
        similar = np.linalg.norm(pic.astype('f')-center,axis=2)<=55
        _, labels = cv2.connectedComponents((inner & mask1 & mask2 & similar).astype('uint8'),connectivity=8)
        idx = labels[at[1],at[0]]
        require(idx and int((labels==idx).sum())>=.2*coverage,
                'Центр детали неотличим от окантовки.')
        safe = (labels==idx) & (gray_now>16)
        if view=='Original':
            # On solid ink only replace an already visible cast. In this
            # branch finish() retains the dark scan's existing luminance.
            safe &= (gray>32) | (np.ptp(pic,axis=2)>12)
        require(safe.sum()>=64 and safe.sum()>=.15*coverage,'Слишком мало видимого пигмента.')
    if not small_peer and note['issue']=='missed' and np.ptp(np.frombuffer(bytes.fromhex(color[1:]),dtype='uint8'))>35:
        # A two-view intersection can leave a jagged edge where the two drawings
        # move slightly. Extend only through the same neutral pigment, within the
        # annotation, stopping at any ink edge or an already colourful neighbour.
        neutral = allowed & (np.ptp(pic,axis=2)<=22) & (gray_now>=108)
        edge = safe & neutral
        for _ in range(7):
            edge = (cv2.dilate(edge.astype('uint8'),np.ones((3,3),'uint8'))>0) & neutral
        if (edge & ~safe).sum() < .045*area:
            safe |= edge
    if (note['issue']=='wardrobe' and note['kind']=='skin' and sample
            and overlap>=.70 and min(a['score'],c['score'])>=.90
            and 22<gray_now[at[1],at[0]]<114 and gray[at[1],at[0]]>210
            and max(r-l,b-t)<=320 and .70*mask2.sum()<=mask1.sum()<=.98*mask2.sum()):
        after,safe,meta=_screened_skin(view,gray,pic,bounds,mask1,mask2,at,color)
        area=int(safe.sum())
    elif small_peer and note['issue']=='wrong_tone':
        # Preserve shading even in a dense screentone. Blending over a very
        # narrow pigment island leaves old colour on both of its edges.
        luma = cv2.cvtColor(pic.astype('f'),cv2.COLOR_RGB2GRAY)
        goal = np.float32(list(bytes.fromhex(color[1:])))
        pivot = float(goal @ np.float32([.299,.587,.114]))
        after = pic.copy()
        after[safe] = np.rint(fx._pigment(luma[safe],pivot,goal)).clip(0,255).astype('uint8')
        require(np.max(np.abs(cv2.cvtColor(after.astype('f'),cv2.COLOR_RGB2GRAY)-luma))<=1,
                'Изменилась светлота детали.')
        meta = dict(method='colour only',tone=pivot)
    else:
        after,_,meta = fx.finish(view,pic,gray,~safe,safe,color[1:])
    changed = (after!=pic).any(axis=2)
    require(not (changed & ~safe).any() and changed.sum()>=48,'Нарушена граница локальной правки.')
    sample_rgb = np.float32(list(bytes.fromhex(measured[1:])))
    before_distance = _distance(np.median(pic[safe],axis=0),sample_rgb)
    after_distance = _distance(np.median(after[safe],axis=0),sample_rgb)
    require(after_distance + 12 < before_distance,'Вся область не приблизилась к образцу.')
    out = current.copy()
    out[sl] = after
    diff = np.zeros_like(guard)
    diff[sl] = changed
    return out,diff,dict(version=VERSION,view=view,box=list(box),color=color,
                         measured=measured if sample else '',source_point=sample,point=[x,y],scan=a,print=c,
                         basis='adjacent' if peer else ('sample' if sample else 'reclassified'),
                         overlap=round(overlap,4),area=area,changed=int(diff.sum()),
                         before_distance=round(before_distance,2),after_distance=round(after_distance,2),
                         render=meta)
