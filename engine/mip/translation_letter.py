"""Conservative lettering on the original pixel grid. No inpainting over artwork."""
from functools import lru_cache
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont



@lru_cache(maxsize=256)
def typeface(path,size):
    return ImageFont.truetype(str(path),size)


def wrap(text,font,width):
    """Minimum raggedness, no clipped glyphs or hard truncation."""
    @lru_cache(None)
    def length(line):
        x,_,r,_ = font.getbbox(line)
        return r-x
    units = []
    for word in text.split():
        while length(word)>width:
            vowels = 'аеёиоуыэюяАЕЁИОУЫЭЮЯaeiouAEIOU'
            cuts = [i for i in range(2,len(word)-1) if word[i-1].isalpha()
                    and any(c in vowels for c in word[:i]) and any(c in vowels for c in word[i:])
                    and word[i] not in 'ьъыЬЪЫйЙ'
                    and word[i].isalpha() and length(word[:i]+'-')<=width]
            if not cuts:
                return None
            preferred = [i for i in cuts if word[i-1] in 'аеёиоуыэюяАЕЁИОУЫЭЮЯaeiouAEIOU' and
                         word[i] not in 'ьъыЬЪЫ' and i>=cuts[-1]-2]
            k = (preferred or cuts)[-1]
            units.append((word[:k]+'-',True))
            word = word[k:]
        units.append((word,False))
    if not units or len(units)>200:
        return None
    best = [None]*len(units)+[(0,[])]
    for i in reversed(range(len(units))):
        choice = None
        line = ''
        for j in range(i,len(units)):
            word,split = units[j]
            line = (line+' '+word).lstrip()
            n = length(line)
            if n>width:
                break
            if best[j+1] is not None:
                penalty = .32 + (1.-n/width)**2
                if len(word)<3 and j+1<len(units):
                    penalty += .2
                cost = penalty+best[j+1][0]
                if not choice or cost<choice[0]:
                    choice = (cost,[line]+best[j+1][1])
            if split:
                break
        best[i] = choice
    return best[0][1] if best[0] else None


def fit(text,width,height,paths,*,dark=False,minimum=12,maximum=36):
    if len(text)>1200 or width<12 or height<minimum:
        return None
    regular = "BalsamiqSans-Bold.ttf" if dark or len(text)<30 else "BalsamiqSans-Regular.ttf"
    best = None
    for name in (regular,"PT_Sans-Narrow-Web-Bold.ttf"):
        for size in range(min(maximum,round(height*.94),round(width*.37)),minimum-1,-1):
            font = typeface(paths[name],size)
            lines = wrap(text,font,width-2)
            if not lines:
                continue
            boxes = [font.getbbox(t) for t in lines]
            row_height = max(round(size*1.07),max(b[3]-b[1] for b in boxes)+1)
            top = min(b[1]+i*row_height for i,b in enumerate(boxes))
            end = max(b[3]+i*row_height for i,b in enumerate(boxes))
            if end-top>height-1:
                continue
            splits = sum(t.endswith('-') for t in lines)
            score = size*(1 if name==regular else .93) - min(4.5,2.1*splits) - (2 if splits else 0)
            if splits and len(text)<=6:
                score -= 15
            if not best or score>best[0]:
                best = (score,font,lines,boxes,row_height,top,end,name,size)
            if not splits or (best and size<best[0]):
                break
    if not best:
        return None
    _,font,lines,boxes,d,top,end,name,size = best
    tile = Image.new("L",(width,height))
    pen = ImageDraw.Draw(tile)
    for i,(line,(x,_,r,_)) in enumerate(zip(lines,boxes)):
        pen.text(((width-r+x)//2-x,(height-(end-top))//2-top+i*d),line,font=font,fill=255)
    return np.asarray(tile),dict(font=name,px=size,lines=lines)


def rectangle(ok,center,goal):
    """Find a rectangle on verified paper, preferring to stay near the existing lettering."""
    cx,cy = center
    ideal_w,ideal_h = goal
    h,w = ok.shape
    if not (0<=cx<w and 0<=cy<h):
        return None
    keep = None
    cols = np.arange(w)[None,:]
    left = np.max(np.where((~ok)&(cols<cx),cols,-1),axis=1)+1
    right = np.min(np.where((~ok)&(cols>=cx),cols,w),axis=1)
    for y in range(max(0,cy-int(ideal_h*.88)),cy+1,3):
        l = np.maximum.accumulate(left[y:])
        r = np.minimum.accumulate(right[y:])
        heights = np.arange(1,h-y+1)
        widths = r-l
        scores = (np.minimum(ideal_w,widths)*np.minimum(ideal_h,heights)) * (
            1-.34*np.minimum(1,abs((2*y+heights)-2*cy)/ideal_h))
        scores[(y+heights<=cy)|(heights<13)|(widths<17)] = 0
        i = int(scores.argmax())
        if scores[i]>0 and (keep is None or scores[i]>keep[0]):
            bw = min(int(widths[i]),ideal_w)
            xx = int(np.clip(cx-bw//2,l[i],r[i]-bw))
            keep = (scores[i],(xx,y,xx+bw,y+i+1))
    return keep[1] if keep else None


def ground(source,box,lines,dark,avoid,approved=False):
    """Mask only ink-sized islands on neutral paper. A connected outline is a veto."""
    x,y,r,b = box
    height,width = source.shape[:2]
    w,h = r-x,b-y
    dx = min(90,max(24,round(w*.38)))
    dy = min(86,max(26,round(h*.3)))
    l,t = max(0,x-dx),max(0,y-dy)
    u,v = min(width,r+dx),min(height,b+dy)
    tile = source[t:v,l:u]
    # Normalize dark narration to the same contrast as a white balloon.
    norm = 255-tile if dark else tile
    gray = cv2.cvtColor(norm, cv2.COLOR_RGB2GRAY)
    white = norm.min(2) >= 222
    roi = np.zeros_like(white,dtype=np.uint8)
    protected = np.zeros_like(roi)
    for a,c,i,j in lines:
        roi[max(0,c-t-1):j-t+1,max(0,a-l-1):i-l+1]=1
    for a,c,i,j in avoid:
        if i<=l or j<=t or a>=u or c>=v:
            continue
        protected[max(0,c-t-2):j-t+2,max(0,a-l-2):i-l+2]=1
    # Noise near white is tolerated. Keep a strict neutral background requirement.
    support = np.count_nonzero(roi)
    if not support or white[roi>0].mean() < (.29 if approved else .36):
        return None,"background"
    if (np.ptp(norm,axis=2)[roi>0]>42).mean() > (.08 if approved else .026):
        return None,"colour"
    n,ids,stats,_ = cv2.connectedComponentsWithStats(np.uint8(gray<210),connectivity=8)
    # A CTC box often omits a punctuation mark or the final narrow character.
    # Recover small neighbouring ink islands; never cross into the next utterance.
    pitch = int(np.clip(np.median([min(i-a,j-c) for a,c,i,j in lines]),9,64))
    cap = min(43,round(pitch*1.17))
    extended = cv2.dilate(roi,np.ones((7,7),"uint8"))
    wide = np.zeros_like(roi)
    wide[max(0,y-t-cap//2):b-t+cap//2,max(0,x-l-cap):r-l+cap] = 1
    near = np.bincount(ids[wide>0],minlength=n)
    veto = np.bincount(ids[protected>0],minlength=n)
    hits = np.bincount(ids[extended>0],minlength=n)
    core = np.bincount(ids[(roi>0)&(gray<160)],minlength=n)
    cx,cy,sx,sy,total = stats.T
    inside = (cx>0)&(cy>0)&(cx+sx<u-l)&(cy+sy<v-t)
    # Restrict extensions to glyphs completely surrounded by flat background.
    solid = np.uint8(norm.min(2)>225)
    exterior = cv2.dilate(1-solid,np.ones((3,3),'uint8'))
    untrusted = cv2.connectedComponentsWithStats(exterior,connectivity=8)
    _,ext,es,_ = untrusted
    ox,oy,ow,oh,_ = es.T
    valid = (ox>0)&(oy>0)&(ox+ow<u-l)&(oy+oh<v-t)&(ow<=2*pitch)&(oh<=2*pitch)
    safe_ext = np.bincount(ids[valid[ext]],minlength=n)
    extra = (near>.83*total) & (sx<=pitch*1.45) & (sy<=pitch*1.45) & (safe_ext==total)
    chosen = ((hits>.44*total)|extra) & inside & (veto==0)
    chosen &= (sx<=max(w+4,32)) & (sy<=max(h+4,32))
    chosen[0]=False
    if core.sum()<6 or core[~chosen].sum()>max(4,.003*core.sum()):
        return None,"outline"
    erase = cv2.dilate(np.uint8(chosen[ids]),np.ones((5,5),'uint8'))>0
    # Clean compression fringes on uniformly neutral paper only.
    flat = (np.ptp(norm,axis=2)<18) & (gray>=210)
    erase |= (roi>0)&flat
    erase &= (norm.min(2)>=210)|chosen[ids]
    if np.any(erase & (protected>0)):
        return None,"neighbour"
    if np.count_nonzero(chosen[ids])>.8*support:
        return None,"density"
    ok = cv2.erode(np.uint8(((norm.min(2)>=218)|erase)&(protected==0)),np.ones((5,5),'uint8'),
                   borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    # For dark rectangular narration restore the contiguous neutral field between
    # white glyphs without spilling over its edge. Coloured pixels are never paper.
    if dark and len(lines)>=2 and np.ptp(tile[y-t:b-t,x-l:r-l],axis=2).max()<25:
        solid_box = np.zeros_like(roi)
        solid_box[y-t:b-t,x-l:r-l] = 1
        free = (solid_box>0) & (protected==0) & ((gray>=173)|erase)
        if free.sum()>.993*solid_box.sum() and not np.any((solid_box>0)&(protected>0)):
            erase |= free
            ok = cv2.erode(np.uint8(((norm.min(2)>=206)|erase)&(protected==0)),np.ones((4,4),'uint8'),
                           borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    # Use only the immediate neighbourhood, even on an open page of white paper.
    center = ((x+r)//2-l,(y+b)//2-t)
    rect = rectangle(ok,center,(int(1.37*w+13),int(1.24*h+15)))
    if not rect:
        return None,"fit"
    return ((l,t,u,v),erase,rect),None


def compose(source,blocks,paths):
    dst = source.copy()
    mask = np.zeros(dst.shape[:2],dtype='uint8')
    metadata = []
    W = dst.shape[1]
    for i,item in enumerate(blocks):
        meta = dict(id=item['id'],status="review",reason=item.get("hold",""))
        metadata.append(meta)
        if item.get("plate") or item.get("hold") or not item.get("translation","").strip():
            meta["reason"] = "caption" if item.get("plate") else item.get("hold") or "empty"
            continue
        x,y,r,b = item["box"]
        if not (0<=x<r<=W and 0<=y<b<=len(dst)):
            raise ValueError("Текст за пределами исходника")
        lines = [a["box"] for a in item["lines"]] or [item["box"]]
        dark = item["paper"]<0
        avoid = [a['box'] for j,other in enumerate(blocks) if i!=j
                 for a in other['lines']]
        region,why = ground(source,item["box"],lines,dark,avoid,item.get("checked",False))
        if not region:
            meta["reason"] = why
            continue
        (l,t,u,v),erase,(left,top,right,bottom) = region
        sample = fit(item["translation"],right-left,bottom-top,paths,dark=dark,
                     minimum=max(11,round(W*.0097)),maximum=max(23,round(W*.025)))
        if not sample:
            meta['reason']="size"
            continue
        ink,style = sample
        alpha = np.zeros_like(erase,dtype="uint8")
        alpha[top:bottom,left:right] = ink
        used = erase|(alpha>0)
        if np.any((mask[t:v,l:u]>0)&used):
            meta['reason']="overlap"
            continue
        tile = dst[t:v,l:u]
        tile[erase] = 0 if dark else 255
        keep = (alpha>0)
        fg = 255 if dark else 12
        a = alpha[keep,None].astype('f')/255
        tile[keep] = np.rint(tile[keep]*(1-a)+fg*a).astype("uint8")
        mask[t:v,l:u][used] = 255
        meta.update(status="typeset",reason="",area=[left+l,top+t,right+l,bottom+t],
                    used=int(used.sum()),**style)
    if not np.array_equal(dst[mask==0],source[mask==0]):
        raise ValueError("Изменения за границами текста")
    return dst,mask,metadata


def reading_copy(clean,ink,blocks,meta,paths):
    """Optional reviewed labels. Never merge caption rectangles into an automatic mask."""
    out = clean.copy()
    mask = ink.copy()
    h,w = clean.shape[:2]
    for b,m in zip(blocks,meta,strict=True):
        if not b.get("plate"):
            continue
        if not b.get("checked") or m["status"]!="review" or b["id"]!=m["id"]:
            raise ValueError("Размещение подписи требует отдельного просмотра")
        x,y,r,d = b["plate"]
        if not (0<=x<r<=w and 0<=y<d<=h and (r-x)*(d-y)<.135*w*h):
            raise ValueError("Подпись за границами допустимой области "+b['id'])
        if mask[y:d,x:r].any():
            raise ValueError("Пересечение подписи с другой правкой "+b["id"])
        style = b.get("plate_style","light")
        dark = style in {"dark","aside"}
        edge = style in {"card","aside"}
        pad = 5 if edge else 2
        sample = fit(b['translation'],r-x-2*pad,d-y-2*pad,paths,dark=dark,
                     minimum=11,maximum=max(21,round(w*.025)))
        if not sample:
            raise ValueError("Подпись не помещается "+b["id"])
        alpha,typo = sample
        sheet = out[y:d,x:r]
        sheet[:] = (20,21,28) if style=="aside" else (0,0,0) if dark else (255,255,255)
        if edge:
            cv2.rectangle(sheet,(0,0),(r-x-1,d-y-1),(235,235,235) if dark else (29,27,34),2)
        layer = sheet[pad:-pad,pad:-pad]
        a = alpha[:,:,None].astype('f')/255
        layer[:]=np.rint(layer*(1-a)+(255 if dark else 14)*a).astype('uint8')
        mask[y:d,x:r]=255
        m.update(status="caption",reason="",area=b["plate"],**typo)
    if not np.array_equal(clean[mask==0],out[mask==0]):
        raise ValueError("Ошибка наложения подписи")
    return out,mask
