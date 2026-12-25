"""Local class-agnostic contours from SAM 2.1 Tiny on the original drawing."""
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
import onnxruntime as rt

ROOT=Path(__file__).resolve().parents[1]

@lru_cache(maxsize=2)
def init(which,gpu):
    opt=rt.SessionOptions()
    opt.enable_mem_pattern=False
    opt.intra_op_num_threads=6
    opt.log_severity_level=3
    providers=(['DmlExecutionProvider'] if gpu else [])+['CPUExecutionProvider']
    return rt.InferenceSession(str(ROOT/'models'/f'sam2.1_hiera_tiny.{which}.onnx'),opt,providers=providers)

def encode(net,g):
    a=cv2.resize(g,(1024,1024),interpolation=cv2.INTER_LINEAR).astype('f')/255
    if a.ndim==2:a=a[:,:,None]
    x=((a-[.485,.456,.406])/[.229,.224,.225]).astype('f').transpose(2,0,1)[None]
    return dict(zip([el.name for el in net.get_outputs()],net.run(None,{'image':x})))

def decode(net,feed,pts,labels,shape):
    xy=np.array(pts,'f')*(1024/np.float32(shape[::-1]))
    n=len(pts)
    args=dict(**feed,point_coords=xy,point_labels=np.array(labels,'f'),
              mask_input=np.zeros((n,1,256,256),'f'),has_mask_input=np.zeros(n,'f'))
    return net.run(None,args)

import semantic as s
import registration
import tint
from review import lab,unit

KINDS={'skin':1,'face':1,'hand':1,'arm':1,'leg':1,'body':1,'hair':2,
       'fabric':3,'clothing':3,'shirt':3,'sleeve':3,'cloak':3,'dress':3,
       'tank top':3,'underwear':3,'trousers':3,
       'metal':4,'sword':4,'armor':4,'wood':4,'stone':4}
def kind(name):
    name=name.lower()
    if name in KINDS:return KINDS[name]
    if name.lower().startswith(('кожан','кожев','leather')):return 3
    from mip.anatomy import profile
    if profile(name):return 1
    for word in name.lower().split():
        key=tint.NAMES.get(word,word)
        if key in KINDS:return KINDS[key]
        if word.startswith(('кож','тел','мышц','плеч','пальц','ног','ладон','сосок','груд','бедр','живот')):return 1
        if word.startswith(('волос','пряд')):return 2
    return 0

def frame(point,boxes,shape):
    x,y=point
    candidates=[r for r in boxes if r[0]<=x<r[2] and r[1]<=y<r[3]]
    return min(candidates,key=s.area,default=[0,0,shape[1],shape[0]])

def center(mask):
    dist=cv2.distanceTransform(np.pad(mask.astype('uint8'),1),cv2.DIST_L2,3)[1:-1,1:-1]
    y,x=np.unravel_index(dist.argmax(),dist.shape)
    return int(x),int(y)

def component(region,x,y,bridge):
    data=region.astype('uint8')
    if bridge:
        data=cv2.morphologyEx(data,cv2.MORPH_CLOSE,np.ones((bridge,bridge),np.uint8))
    _,cc=cv2.connectedComponents(data)
    if not cc[y,x]:return np.zeros_like(region)
    return (cc==cc[y,x])&region

def page_labels(g,rgb,job,boxes,points):
    from surfaces import GROUP
    if job.get('_labels') is not None:return job['_labels']
    labels=np.zeros_like(g)
    net=s.session('skin',True)
    for r in {tuple(frame(p,boxes,g.shape)) for p in points}:
        part=s.crop(labels,r)
        first=GROUP[s.segment(net,s.crop(g,r))]
        second=GROUP[s.segment(net,s.crop(rgb,r))]
        part[:]=np.where(first==0,second,first)
    return labels

def classify(labels,requested):
    hits=np.bincount(labels[requested],minlength=6)
    hits[1]+=hits[5]
    return int(np.argmax(hits[1:5])+1) if hits[1:5].max()>.45*requested.sum() else 0

def outline(g,rgb,labels,blocked,boxes,point,cls,reference=False):
    """Select the smallest coherent part that explains a positive point."""
    r=frame(point,boxes,g.shape)
    x,y=point[0]-r[0],point[1]-r[1]
    gray,color,L,stop=[s.crop(im,r) for im in (g,rgb,labels,blocked)]
    free=~stop&(gray>46)
    if not free[y,x]:raise ValueError('Нажмите чуть дальше от линии или текста.')
    known=(L==cls) if cls else np.zeros_like(free)
    if cls==1:known|=L==5
    # A user-confirmed skin patch can itself have been parsed as a shirt.
    conflict=np.isin(L,[2,3,5])&~known
    if cls in (1,2,3):
        identity=component(known&free,x,y,11)
        if identity.sum()>60 and identity.mean()<.58 and (reference or cls==2):
            return place(g,identity,r),'parser'
    ab=lab(color)
    candidates=[]
    near=unit(ab-ab[y,x])<20
    def add(mask,prior,name):
        if not mask[y,x] or mask.mean()>.58:return
        pixels=mask&free
        area=int(pixels.sum())
        if area<24:return
        w,h=cv2.boundingRect(pixels.astype('uint8'))[2:]
        if min(w,h)<4:return
        purity=float(known[pixels].mean()) if cls and known[y,x] else 0
        clash=float(conflict[pixels].mean()) if cls and known[y,x] else 0
        score=prior+.30*purity+.24*near[pixels].mean()-.47*clash
        score-=max(0,area/gray.size-.065)*2.6
        if not known[y,x] and cls==1:score+=.40*near[pixels].mean()
        if area<100:score-=.23
        candidates.append((score,pixels,name))
    # Work in original coordinates. Ink cells and chromatic islands serve
    # as independent proposals when the instance model misses a tiny part.
    add(component(known&free,x,y,9),.43,'parser')
    add(component(free&near,x,y,3),.25,'colour')
    add(component(free&(gray>115),x,y,0),.32,'ink')
    try:
        feed=encode(init('encoder',True),gray)
        delta=max(5,min(14,min(gray.shape)//28))
        pts=[[x,y]]
        for dx,dy in [(0,-delta),(delta,0),(-delta,0),(0,delta)]:
            u,v=x+dx,y+dy
            if 0<=u<gray.shape[1] and 0<=v<gray.shape[0] and free[v,u] and near[v,u]:
                pts.append([u,v])
        runs=[decode(init('decoder',False),feed,[[p,[0,0]]],[[1,-1]],gray.shape) for p in pts]
        ms,ss=[np.concatenate(values) for values in zip(*runs)]
        sam=[]
        for z,score in zip(ms.reshape(-1,256,256),ss.ravel()):
            if not np.isfinite(score):continue
            zone=cv2.resize(z,gray.shape[::-1])>0
            if zone.mean()>.54:continue
            if not zone[y,x]:continue
            zone=component(zone,x,y,0)
            if zone.mean()<.15:sam.append(zone)
            add(zone,.49+.21*max(0,float(score)),'sam')
        if len(sam)>=3:
            stable=np.mean(sam,axis=0)>=.50
            add(component(stable,x,y,0),.68,'consensus')
    except (OSError,ValueError,RuntimeError,rt.capi.onnxruntime_pybind11_state.RuntimeException,
            rt.capi.onnxruntime_pybind11_state.NoSuchFile) as err:
        print('SAM unavailable',err,flush=True)
    if not candidates:raise ValueError('Нет надёжного контура. Уточните точку или выберите «Область».')
    _,region,via=max(candidates,key=lambda row:row[0])
    if cls in (1,2,3) and known[y,x]:
        region&=~conflict
    return place(g,region,r),via

def place(g,region,rect):
    full=np.zeros_like(g,bool)
    s.crop(full,rect)[:]=region
    return full

def palette(rgb,sel,cls):
    image=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    valid=sel&(image[:,:,0]>45)&(image[:,:,0]<247)
    ab=image[:,:,1:].astype('f')-128
    if cls==1:
        a,b=ab.transpose(2,0,1)
        valid&=(a>4)&(b>5)&(a+b>13)&(b<43)&(a<40)
    if valid.sum()<14:raise ValueError('Мало полутонов. Покажите другой образец на том же предмете.')
    mid=np.median(ab[valid],axis=0)
    valid&=unit(ab-mid)<22
    if valid.sum()<12:raise ValueError('Смешаны разные оттенки. Уточните образец.')
    light=image[:,:,0][valid]
    q=np.percentile(light,[30,70])
    values=ab[valid]
    dark=np.median(values[light<=q[0]],axis=0)
    bright=np.median(values[light>=q[1]],axis=0)
    return dict(ab=np.median(values,axis=0).tolist(),slope=np.clip(bright-dark,-14,14).tolist(),
                luma=float(np.median(light)),pixels=int(valid.sum()))

def blend(rgb,mask,pal,cls):
    """Map chroma while keeping the local shading and the source geometry."""
    x,y,w,h=cv2.boundingRect(mask.astype('uint8'))
    rect=np.s_[y:y+h,x:x+w]
    part=mask[rect]
    old=rgb[rect]
    z=cv2.cvtColor(old,cv2.COLOR_RGB2LAB).astype('f')
    light=z[:,:,0]
    shade=np.clip((light-np.median(light[part]))/95,-.65,.65)
    goal=np.array(pal['ab'],'f')+shade[:,:,None]*np.array(pal['slope'],'f')
    # A near-white canvas has no chroma headroom. Restrict changes to
    # highlights and keep existing local gradients and ink.
    if cls==1:
        goal[:,:,0]+=np.clip(-shade*4,-2,3)
    goal*=np.clip((light-27)/52,.12,1)[:,:,None]
    target=z.copy()
    target[:,:,1:]=128+goal
    if pal.get('white_fabric'):
        # A white garment still has dark creases. Lift midtones smoothly
        # while leaving dark ink and existing bright highlights in place.
        gain=np.clip((211-np.median(light[part]))*.65,0,42)
        target[:,:,0]+=gain*np.clip((light-42)/60,0,1)*np.clip((255-light)/64,0,1)
    if cls in (1,2,3):
        target[:,:,0]-=np.clip((light-218)*.46,0,15)*np.clip(unit(goal)/17,0,1)
    result=rgb.copy()
    dst=result[rect]
    coloured=cv2.cvtColor(target.round().clip(0,255).astype('uint8'),cv2.COLOR_LAB2RGB)
    dst[part]=coloured[part]
    return result

def contextual(g,rgb,request,boxes,job,hints,protected):
    point=center(request)
    points=[point]
    if hints['mode']=='sample':
        x,y=hints['point']
        if not (0<=x<g.shape[1] and 0<=y<g.shape[0]) or protected[y,x] or request[y,x]:
            raise ValueError('Укажите образец вне выделения, вдали от текста и контуров.')
        points.append((x,y))
    labels=page_labels(g,rgb,job,boxes,points)
    cls=kind(hints['material'])
    if not cls and not hints['material'].strip():
        if hints['mode']=='sample':
            # The incorrect patch may have the wrong class. Trust the good
            # example first, but don't treat a single noisy pixel as evidence.
            spot=np.zeros_like(g,'uint8')
            cv2.circle(spot,points[-1],6,1,-1)
            cls=classify(labels,(spot>0)&~protected)
        if not cls:cls=classify(labels,request)
    evidence={}
    if hints.get('expand'):
        selected=None
        if cls==1:
            from mip import anatomy
            import sqlite3
            part=anatomy.profile(hints.get('name') or hints['material'])
            if not hints['material'].strip() and np.mean(labels[request]==1) >= .85:
                part='skin'
            if part:
                try:
                    selected=anatomy.select(g,rgb,protected,frame(point,boxes,g.shape),point,part,job)
                except (OSError,ValueError,RuntimeError,cv2.error,sqlite3.Error,
                        rt.capi.onnxruntime_pybind11_state.NoSuchFile,
                        rt.capi.onnxruntime_pybind11_state.RuntimeException) as error:
                    print('Part selection unavailable',error,flush=True)
                if selected is None and part in anatomy.FINE:
                    raise ValueError('Граница мелкой детали неоднозначна. Укажите точку ближе к центру или выберите «Область».')
        if selected is not None:
            region,evidence=selected
            via='anatomy'
        else:
            region,via=outline(g,rgb,labels,protected,boxes,point,cls)
        if cls==3:
            import garment
            try:whole=garment.selection(g,rgb,protected,boxes,point,region,job)
            except (OSError,ValueError,RuntimeError,cv2.error,rt.capi.onnxruntime_pybind11_state.NoSuchFile,
                    rt.capi.onnxruntime_pybind11_state.RuntimeException) as error:
                print('Garment selection unavailable',error,flush=True)
                whole=None
            if whole is not None:region,via=whole,'garment'
        owner=[r for r in job.get('chapter',{}).get('rects',[]) if r[0]<=point[0]<r[2] and r[1]<=point[1]<r[3]]
        if cls==1 and via in ('sam','consensus') and labels[point[1],point[0]]!=1:
            # Drop loose fingers of the proposal already coloured as skin.
            ab=lab(rgb)
            red,yellow=ab.transpose(2,0,1)
            skin=(labels==1)&(red>=-2)&(yellow>7)&(red+yellow>14)&(yellow<42)
            region&=~skin
            region=component(region,*point,3)
        if len(owner)==1 and cls==2:
            region&=place(g,True,owner[0])
    else:
        region,via=request.copy(),'exact'
    if hints['mode']=='sample':
        if evidence.get('profile') in ('nail','detail'):
            other=anatomy.select(g,rgb,protected,frame(points[1],boxes,g.shape),points[1],part,job)
            if other is None:
                raise ValueError('Не вижу границу детали в образце. Укажите её центр или выберите оттенок.')
            donor,route=other[0],'sample'
            evidence['reference']=other[1]['entity']
        else:
            donor,route=outline(g,rgb,labels,protected,boxes,points[1],cls,True)
        if np.count_nonzero(donor&region)>.45*donor.sum():
            raise ValueError('Образец совпал с исправляемым объектом. Выберите другой или включите точную маску.')
        donor&=~region
        pal=palette(rgb,donor,0 if evidence.get('profile') in ('nail','detail') else cls)
    elif hints['mode']=='color' or hints.get('requested_color'):
        code=hints.get('requested_color') or hints['color']
        color=np.array(list(bytes.fromhex(code[1:])),np.uint8)
        pal=dict(ab=lab(color.reshape(1,1,3))[0,0].tolist(),slope=[0,0])
        if code.lower()=='#ffffff' and cls==3:pal['white_fabric']=True
        route='color'
    elif cls in (1,2,3):
        # Prefer an unoccluded portion of this figure within this frame.
        rect=frame(point,boxes,g.shape)
        scope=place(g,True,rect)
        rects=job.get('chapter',{}).get('rects',[])
        owners=[r for r in rects if r[0]<=point[0]<r[2] and r[1]<=point[1]<r[3]]
        if evidence.get('actor'):
            actor=anatomy.owner(job,point,rect)
            scope&=place(g,True,actor['rect'])
        if owners:
            scope&=place(g,True,min(owners,key=s.area))
        for r in rects:
            if r not in owners and s.intersection(r,rect)>0:s.crop(scope,r)[:]=False
        valid=scope&~protected&~region&(labels==cls)
        if cls==1:valid|=scope&~protected&~region&(labels==5)
        dist=cv2.distanceTransform((~region).astype('uint8'),cv2.DIST_L2,3)
        nearby=valid&(dist<max(65,.16*min(g.shape)))
        route='figure'
        if len(owners)>1 and not evidence.get('actor'):
            raise ValueError('Здесь пересекаются фигуры. Укажите образец на нужном персонаже.')
        limb=None
        if cls==1 and len(owners)==1 and evidence.get('profile') not in ('nail','detail'):
            import pose
            try:limb=pose.limb_reference(g,point,owners[0],valid)
            except (OSError,ValueError,RuntimeError,cv2.error,
                    rt.capi.onnxruntime_pybind11_state.NoSuchFile,
                    rt.capi.onnxruntime_pybind11_state.RuntimeException) as error:
                print('Pose unavailable',error)
        try:
            if limb is not None:
                try:
                    pal=palette(rgb,limb,cls)
                    route='limb'
                except ValueError:pal=palette(rgb,nearby,cls)
            else:pal=palette(rgb,nearby,cls)
        except ValueError:
            if not owners and cls!=1:raise ValueError('Не вижу надёжного образца. Укажите такой же предмет.')
            try:pal=palette(rgb,valid,cls)
            except ValueError:
                if cls!=1:raise
                if evidence.get('actor'):
                    from direction import swatch
                    code=swatch(actor['card'].get('skin',''))[1]
                    if not code:raise ValueError('Не вижу образца кожи. Укажите образец на этом персонаже.')
                    color=np.array(list(bytes.fromhex(code)),np.uint8)
                    route='card'
                    pal=dict(ab=lab(color.reshape(1,1,3))[0,0].tolist(),slope=[-5,-3])
                else:
                    route='skin-default'
                    pal=dict(ab=[12,17],slope=[-6,-4])
        if evidence.get('profile')=='detail':
            pal=dict(pal,ab=[min(38,pal['ab'][0]+7),pal['ab'][1]*.78])
    else:
        return None,region,dict(route=via,kind=cls)
    if cls==1 and route!='color' and hints.get('expand'):
        # A click in one bad patch is not permission to normalize a whole body.
        bad=unit(lab(rgb)-np.array(pal['ab'],'f'))>13
        if bad[point[1],point[0]] and via not in ('sam','consensus','anatomy'):
            focus=component(region&bad,*point,5)
            if focus.sum()>=12:region=focus
    meta=dict(route=via,donor=route,kind=cls,palette=pal)
    if evidence:meta['part']=evidence
    return blend(rgb,region,pal,cls),region,meta
