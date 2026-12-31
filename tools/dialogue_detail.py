"""Optional text crops from the current scan. No OCR transcript or extra request."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from mip import translation_scan
from mip.runtime import digest,local

# Same detector as Config/translation.json. No translation or language model
# is needed, and absence of the optional detector keeps the old input format.
DETECTOR='97c434ae8deaad83513fb132b605d5085a3af8ffac2cb15e2aa096815c206172'
LABEL=('Фрагменты реплик 1:1 с первого скана. Порядок ячеек слева направо '
       'по строкам. Найди их на первом скане по xy_1000. Это только подписи, не отдельные панели.')


def available(root,provider):
    if provider!='grok':
        return ''
    try:
        path=local(root,Path('models/translation/det.onnx'))
        if path.is_file() and path.stat().st_size==1816958 and digest(path)==DETECTOR:
            return DETECTOR
    except (OSError,ValueError):
        pass
    return ''


@lru_cache(maxsize=1)
def detector(path,stamp):
    return translation_scan.session(path)


def group_boxes(detections,scale):
    """Cluster adjacent text lines. Filter isolated sound marks and large art."""
    groups=[]
    def distance(a,b):
        x,y,r,t=a
        left,top,right,bottom=b
        overlap=min(right,r)-max(x,left)
        if overlap<.3*min(r-x,right-left):
            return float('inf')
        dx=abs((x+r)-(left+right))
        if dx>.9*max(r-x,right-left) or max(t,bottom)-min(y,top)>scale*295:
            return float('inf')
        return max(y-bottom,top-t,0)+dx*.18
    for (x,y,r,b),prob in detections:
        if prob<.53 or not (scale*8<b-y<scale*84) or not (scale*21<r-x<scale*320):
            continue
        box=(x,y,r,b)
        best=min(groups,key=lambda g:distance(g,box),default=None)
        if best and distance(best,box)<scale*18:
            x=min(x,best[0])
            y=min(y,best[1])
            r=max(r,best[2])
            b=max(b,best[3])
            groups.remove(best)
        groups.append((x,y,r,b))
    usable=[g for g in groups if g[3]-g[1]>scale*23 and g[2]-g[0]>scale*32]
    return sorted(usable,key=lambda b:((b[1]//(scale*80)),-b[0]))[:16]


def sheet(src,boxes):
    if len(boxes)<3:
        return None
    w,h=src.size
    cols=3 if len(boxes)<13 else 4
    coords=[]
    pad=round(8*max(w,h)/1800)
    rects=[(max(0,l-pad),max(0,t-pad),min(w,r+pad),min(h,b+pad)) for l,t,r,b in boxes]
    widths=[390]*cols
    heights=[390]*((len(boxes)+cols-1)//cols)
    for i,(l,t,r,b) in enumerate(rects):
        widths[i%cols]=max(widths[i%cols],r-l+16)
        heights[i//cols]=max(heights[i//cols],b-t+24)
    result=Image.new('RGB',(sum(widths),sum(heights)),'#999999')
    for i,(l,t,r,b) in enumerate(boxes):
        im=src.crop(rects[i])
        row,col=divmod(i,cols)
        x=sum(widths[:col])+(widths[col]-im.width)//2
        y=sum(heights[:row])+(heights[row]-im.height)//2
        result.paste(im,(x,y))
        coords.append([round(500*(l+r)/w),round(500*(t+b)/h)])
    return result,coords


def prepare(root,provider,images):
    if len(images)>=4:
        return None
    stamp=available(root,provider)
    if not stamp:
        return None
    net=detector(local(root,Path('models/translation/det.onnx')),stamp)
    src=images[0]
    boxes=translation_scan.detect(net,np.asarray(src.convert('RGB'))[:,:,::-1].copy(),1280)
    return sheet(src,group_boxes(boxes,max(src.size)/1800))
