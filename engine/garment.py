"""Extend an anchored Fix selection to visible pieces of one garment."""
import cv2
import numpy as np
import object_mask as om
import semantic as s
from review import lab,unit


def collect_pieces(allowed,anchor,agreement,similar,disconnected):
    """Keep the anchored cloth and separately supported visible fragments."""
    shape=allowed.shape
    _,labels,stats,_=cv2.connectedComponentsWithStats(allowed.astype('uint8'),connectivity=8)
    if len(stats)<2:return allowed
    distance=cv2.distanceTransform((~anchor).astype('uint8'),cv2.DIST_L2,3)
    gap=max(9,.08*min(shape))
    keep=np.zeros(len(stats),bool)
    for k in range(1,len(stats)):
        if stats[k,4]<6:continue
        l,t,w,h=stats[k,:4]
        region=np.s_[t:t+h,l:l+w]
        part=labels[region]==k
        if (anchor[region]&part).any():
            keep[k]=True
        elif np.min(distance[region][part])<=gap:
            support=agreement[region][part].mean()
            match=similar[region][part].mean()
            # A separate piece needs independent support from the *same*
            # prompted object, even if its colour matches perfectly.
            keep[k]=(support>=.50 and match>=.50 and
                     disconnected[region][part].mean()>=.60)
    return keep[labels]


def small_details(result,gray,mono,rendered,barred,protected,similar,ab):
    """Include a nearby strap or trim that both parses recognize as a detail."""
    distance=cv2.distanceTransform((~result).astype('uint8'),cv2.DIST_L2,3)
    span=max(12,.13*min(result.shape))
    detail=(mono==11)&np.isin(rendered,(10,11))&~barred&similar
    _,labels,stats,_=cv2.connectedComponentsWithStats(detail.astype('uint8'),connectivity=8)
    chosen=np.zeros_like(result)
    for k in range(1,len(stats)):
        if not 14<=stats[k,4]<=.16*result.sum():continue
        x,y,w,h=stats[k,:4]
        r=np.s_[y:y+h,x:x+w]
        part=labels[r]==k
        # At least one edge must nearly touch the selected silhouette.
        # Refuse separate accessories and details far beyond a fold.
        edge=distance[r][part]
        if edge.min()<=max(5,.018*min(gray.shape)) and np.percentile(edge,80)<=span:
            result[r]|=part
            chosen[r]|=part
    if chosen.any():
        # Thin trim can be mistaken for hair in both views. Follow its own
        # distinctive colour only a short way from a confirmed trim patch.
        center=np.median(ab[chosen],axis=0)
        if unit(center)>=12:
            local=cv2.distanceTransform((~chosen).astype('uint8'),cv2.DIST_L2,3)
            margin=max(9,min(34,.065*min(gray.shape)))
            follow=(local<=margin)&(distance<=1.35*span)&(unit(ab-center)<16)&~protected&(gray>46)
            follow&=np.isin(mono,(0,3,10,11))&np.isin(rendered,(0,3,10,11))
            reaches=collect_pieces(follow|chosen,chosen,chosen,similar,chosen)
            if reaches.sum()<=3.5*chosen.sum():result|=reaches
    return result


def proposals(gray,rgb,point,anchor):
    """Query original and painted views near points safely inside the anchor."""
    decoder=om.init('decoder',False)
    dist=cv2.distanceTransform(anchor.astype('uint8'),cv2.DIST_L2,3)
    _,depth,_,inner=cv2.minMaxLoc(dist)
    points=[point]
    if depth>=4 and np.linalg.norm(np.subtract(point,inner))>=8:points.append(inner)
    for image in (gray,rgb):
        feed=om.encode(om.init('encoder',True),image)
        for p in points:
            masks,scores=om.decode(decoder,feed,[[p,[0,0]]],[[1,-1]],gray.shape)
            for sam,score in zip(masks.reshape(-1,256,256),scores.ravel()):
                if not np.isfinite(score) or score<.16:continue
                wanted=cv2.resize(sam,gray.shape[::-1],interpolation=cv2.INTER_LINEAR)>0
                if wanted.mean()>.62 or not wanted[point[1],point[0]]:continue
                if (wanted&anchor).sum()<.43*anchor.sum():continue
                yield wanted,float(score),image.ndim==2


def selection(g,rgb,blocked,boxes,point,old,job,retry=True):
    x,y=point
    panel=om.frame(point,boxes,g.shape)
    bodies=[b for b in job.get('chapter',{}).get('rects',[]) if b[0]<=x<b[2] and b[1]<=y<b[3]]
    # Use the enclosing detection as a search window. The click and the
    # object mask establish identity, not the rectangular detection.
    r=panel
    if bodies:
        body=max(bodies,key=s.area)
        pad=max(12,round(.055*min(body[2]-body[0],body[3]-body[1])))
        r=[max(body[0]-pad,panel[0]),max(body[1]-pad,panel[1]),
           min(body[2]+pad,panel[2]),min(body[3]+pad,panel[3])]
    raw,color,protected,anchor=[s.crop(im,r) for im in (g,rgb,blocked,old)]
    local=(x-r[0],y-r[1])
    if anchor.sum()<50:return None
    net=s.session('skin',True)
    mono=s.segment(net,raw)
    rendered=s.segment(net,color)
    cloth=(mono==10)|(rendered==10)
    core=(mono==10)&(rendered==10)
    # Prefer the source when it identifies open skin, even if the existing
    # output incorrectly painted it the same colour as the garment.
    barred=protected|(raw<=46)|np.isin(mono,[1,2,4,5,6,7,8,9])
    barred|=np.isin(rendered,[1,2,3,4,5,6,7,8,9])&~core
    ab=lab(color)
    center=np.median(ab[anchor&~barred] if (anchor&~barred).any() else ab[anchor],axis=0)
    similar=unit(ab-center)<27
    def from_trim():
        # A click on a narrow strap can produce only a trim proposal.
        # Find a nearby cloth point, then require the larger proposal to
        # independently select some of the original trim.
        if not retry or anchor.sum()>.016*raw.size:return None
        distance=cv2.distanceTransform((~anchor).astype('uint8'),cv2.DIST_L2,3)
        near=(rendered==10)&~barred&similar&(distance<.20*min(raw.shape))&~anchor
        depth=cv2.distanceTransform(near.astype('uint8'),cv2.DIST_L2,3)
        weight=depth/(1+distance/45)
        _,score,_,(px,py)=cv2.minMaxLoc(weight)
        if score<3:return None
        p=(px+r[0],py+r[1])
        labels=om.page_labels(g,rgb,job,boxes,[p])
        new_anchor,_=om.outline(g,rgb,labels,blocked,boxes,p,3)
        larger=selection(g,rgb,blocked,boxes,p,new_anchor,job,retry=False)
        if larger is None or larger.sum()<2*old.sum():return None
        if (larger&old).sum()<max(24,.07*old.sum()):return None
        return larger

    ranked=[]
    for wanted,score,original in proposals(raw,color,local,anchor):
        pixels=wanted&~protected
        material=pixels&cloth&~barred
        if material.sum()<70 or material.sum()<.42*pixels.sum():continue
        rank=(.35*score+.43*material.sum()/pixels.sum()+.18*similar[material].mean()
              +.16*np.sqrt(min(material.sum()/max(1,anchor.sum()),3)/3))
        ranked.append((rank,wanted,original))
    if not ranked:return from_trim()
    ranked.sort(key=lambda row:row[0],reverse=True)
    first=ranked[0][1]
    peer=[m for _,m,_ in ranked[1:] if (m&first).sum()>=.62*min(m.sum(),first.sum())]
    vote=np.mean([first,*peer],axis=0)
    paired=any(original and (m&first).sum()>=.62*min(m.sum(),first.sum())
               for _,m,original in ranked)
    support=(vote>=.50)&(first|core)
    good=(support&cloth&~barred)
    # A small hole can be a missed fold. Fill it only inside the candidate
    # silhouette, preserving skin, ink and unrelated background.
    size=max(3,min(7,round(min(raw.shape)/85)))|1
    closed=cv2.morphologyEx(good.astype('uint8'),cv2.MORPH_CLOSE,np.ones((size,size),np.uint8))>0
    good|=closed&support&~barred&similar
    result=collect_pieces(good,anchor,vote>=.50,similar,(vote>=.65)&(core|paired))
    if result.sum()<max(70,.45*anchor.sum()) or not result[local[1],local[0]]:return from_trim()
    # Keep folds already selected when the monochrome parser mistakes cloth
    # for skin. This exception cannot grow into a new blue patch: it requires
    # the initial contour, colour material class and nearby accepted fabric.
    near=cv2.distanceTransform((~result).astype('uint8'),cv2.DIST_L2,3)<max(10,.063*min(raw.shape))
    result|=anchor&near&(mono==1)&(rendered==10)&~protected&(raw>46)&similar
    result=small_details(result,raw,mono,rendered,barred,protected,unit(ab-center)<34,ab)
    if center[0]<7 or center[1]<5:
        # A visible warm hand can be mislabeled as part of a cool sleeve.
        # Drop only warm edge pixels connected to skin outside the result.
        warm=(ab[:,:,0]>10)&(ab[:,:,1]>10)&~similar
        neighbors=warm&~result&((mono==1)|(rendered==1))
        reach=cv2.dilate(neighbors.astype('uint8'),np.ones((15,15),np.uint8))>0
        result&=~(warm&reach)
    return om.place(g,result,r)
