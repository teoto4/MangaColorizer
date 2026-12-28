"""Identify clipped heads from *unmodified* scans and verify the corresponding printed cell.

No new track can be created. A prior needs two detections, the same directly
recognised subject on both sides, a repeated view here, and ink-black hair
across the original panels. A different hair style, page cut or guess is a veto.
"""
import numpy as np
import cv2
from .wardrobe import check
from .cloth_colour import linear_lab
from .cloth_highkey import portrait
from .cloth_relight import structure

VERSION='moss-clipped-head-1'


def box_area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])


def overlap(b,c):
    return box_area((max(b[0],c[0]),max(b[1],c[1]),min(b[2],c[2]),min(b[3],c[3])))


def uncovered(meta,gray,owners,grid):
    """Only revisit large partial figures with direct high-key hair evidence at an edge."""
    h,w=gray.shape
    check(gray.shape==owners.shape and grid.shape==(*gray.shape,4))
    check(np.isfinite(grid).all())
    occupied={r['figure'] for r in meta['heads'] if r['figure']}
    required=[]
    for p,r in enumerate(meta['figures'],1):
        if p in occupied or r['score']<.62:
            continue
        x,y,u,v=box=r['rect']
        if (min(x,y,w-u,h-v)>.02*min(w,h) or min(v-y,u-x)<.18*min(w,h)
                or box_area(box)<.066*h*w):
            continue
        field=grid[y:v,x:u]
        hair=(field[...,2]-field[:,:,[0,1,3]].max(2))>.14
        support=(owners[y:v,x:u]==p)&hair
        if int(support.sum())<max(4400,.040*box_area(box)):
            continue
        values=gray[y:v,x:u][support]
        if np.median(values)<166 or (values<44).mean()>.24:
            continue
        required.append(p)
    return required


def pair(meta,owners,individuals,probes):
    """Require matching geometry at two other detector resolutions and no existing head."""
    check(len(probes)==2)
    result=[]
    for k in individuals:
        choices=[]
        for detected in probes:
            valid=[]
            for rect,confidence in detected:
                l,t,r,b=rect
                if not np.isfinite(confidence) or confidence<.56 or not (0<=l<r<=owners.shape[1] and 0<=t<b<=owners.shape[0]) or min(r-l,b-t)<130:
                    continue
                if any(overlap(row['head'],rect)>.10*box_area(rect) for row in meta['heads']):
                    continue
                fraction=overlap(rect,meta['figures'][k-1]['rect'])/box_area(rect)
                support=owners[t:b,l:r]
                if (fraction>=.81 and (support==k).mean()>=.39 and
                        ((support!=0)&(support!=k)).mean()<.16):
                    valid.append((rect,confidence))
            if len(valid)==1:
                choices.append(valid[0])
        if len(choices)!=2:
            continue
        a,b=[r for r,_ in choices]
        if overlap(a,b)<.82*max(map(box_area,(a,b))):
            continue
        rect,score=max(choices,key=lambda p:box_area(p[0]))
        h=portrait(rect,score)
        h.update(figure=k,alternative=list(choices[0] if list(a)!=list(rect) else choices[1]))
        result.append(h)
    return result


def compare(page,box,dist,rows,links,dark):
    """Reject local ambiguities even if the whole volume favours a recurring lead."""
    check(dist.shape==(4,len(rows)) and np.isfinite(dist).all())
    if np.min(dist)<-1e-5:
        return
    position=range(page-1,page+2)
    winners=[]
    for p in position:
        available=[]
        for k,r in enumerate(rows):
            if r['page']!=p or r['score']<.58 or not r.get('figure'):
                continue
            link=links.get((p,r['figure']))
            key=link['track'] if link else None
            value=float(.70*dist[0,k]+.30*np.median(dist[:,k]))
            available.append((value,k,key))
        if not available:
            return
        score,j,track=min(available)
        if (not track or score>.154 or dist[1,j]>.19 or dist[:,j].max()>.24 or
                not dark.get(j,False) or rows[j]['score']<.74):
            return
        if p==page and overlap(box,rows[j]['head'])>.02*box_area(box):
            return
        competitors=[s for s,k,t in available if t!=track]
        if not competitors or min(competitors)<score+.033:
            return
        winners.append((track,j,score))
    if (len({i for i,_,_ in winners})!=1 or np.mean([s for _,_,s in winners])>.141 or
            len({r['page'] for k,r in enumerate(rows) if k in dark and dark[k] and
                 links.get((r['page'],r['figure']),{}).get('track')==winners[0][0]})<4):
        return
    return dict(track=winners[0][0],heads=[j for _,j,_ in winners],scores=[round(s,5) for _,_,s in winners])


def region(gray,rgb,box,person,owner,grid,paper):
    """Reconstruct only the main connected hair cell. Closed ink can veto a facial parser."""
    check(gray.shape==owner.shape==paper.shape and rgb.shape==(*gray.shape,3) and grid.shape==(*gray.shape,4))
    h,w=gray.shape
    l,t,r,b=box
    check(person>0 and 0<=l<r<=w and 0<=t<b<=h)
    dx,dy=round((r-l)*.15),round((b-t)*.12)
    ext=[max(0,l-dx),max(0,t-dy),min(w,r+dx),min(h,b+dy)]
    x,y,u,a=ext
    tile=np.s_[y:a,x:u]
    g=gray[tile]
    lab=linear_lab(rgb[tile])
    occupied=owner[tile]
    inside=(occupied==0)|(occupied==person)
    free=paper[tile]==0
    score=grid[tile]
    hair=score[:,:,2]-score[:,:,[0,1,3]].max(2)
    energy=np.linalg.norm(lab[:,:,1:],axis=-1)
    unit=lab[:,:,1:]/np.maximum(energy[:,:,None],1.)
    core=(occupied==person)&(hair>.14)&(energy>11)&free
    if core.sum()<max(3900,.045*box_area(box)):
        return
    angle=np.median(unit[core],axis=0)
    if np.linalg.norm(angle)<.8:
        return
    angle/=np.linalg.norm(angle)
    cosine=unit@angle
    same=(cosine>.90)&(energy>11)
    if same[core].mean()<.70 or np.median(energy[core])<16:
        return
    choices=[]
    for th in [82,112,131,154,176]:
        n,labels,st,_=cv2.connectedComponentsWithStats(((g>th)&free).astype('u1'),connectivity=4)
        counts=st[:,4]
        def vote(m):
            return np.bincount(labels[m],minlength=n)
        valid=((counts>=4200)&(vote(core)>np.maximum(.05*counts,.21*core.sum()))&
               (vote(same)>.86*counts)&(vote(occupied==person)>.47*counts)&
               (vote(~inside)<.015*counts))
        valid[0]=False
        if valid.sum()==1:
            choices.append((valid[labels],th,labels,n))
    if len(choices)<3:
        return
    base,threshold,components,n=choices[0]
    if min((base&other).sum()/max(base.sum(),other.sum()) for other,*_ in choices[1:])<.77:
        return
    reach=cv2.distanceTransform((~base).astype('u1'),cv2.DIST_L2,3)
    ok=(energy>7)&(cosine>.84)&(lab[:,:,0]>17)
    m=(base|((reach<=2.4)&ok))&inside&free&(g>5)&(lab[:,:,0]>6)
    pixels=lab[m]
    if (np.median(pixels[:,0])<64 or np.median(g[m])<178 or
            (np.median(pixels[:,2])<8 and np.median(pixels[:,1])<8)):
        return
    registered=structure(g,rgb[tile],m)
    if registered<.94:
        return
    # Residual hue can spill outside a strong ink line onto clear paper.
    # Require a separate white region with independent neutral evidence.
    count=np.bincount(components.ravel(),minlength=n)
    neutral=(g>230)&(lab[:,:,0]>90)&(energy<6)
    background=(np.bincount(components[neutral],minlength=n)>.44*count)&(count>700)
    background[0]=False
    fringe=background[components]&~m&(reach<.055*max(r-l,b-t))&free&inside
    fringe&=(energy>3)&(cosine>.91)&(lab[:,:,0]>84)&(g>231)
    if fringe.sum()>.08*m.sum():
        fringe[:]=False
    return tile,m,lab,fringe,dict(rect=ext,ink=[v[1] for v in choices],registered=registered,
                                 support=int(m.sum()),fringe=int(fringe.sum()))



def ink(source,grid,rect):
    x,y,r,b=rect
    field=grid[y:b,x:r]
    actual=source[y:b,x:r][field[...,2]-field[:,:,[0,1,3]].max(2)>.15]
    return bool(len(actual)>500 and np.median(actual)<30 and (actual<55).mean()>.55)


def recolour(sample):
    return np.rint(cv2.cvtColor(np.ascontiguousarray(sample[None],dtype='f'),cv2.COLOR_LAB2RGB)[0]*255).clip(0,255).astype('u1')


def rebalance(lab,mask,example,strength=.84):
    """Match a highlight, not deep black. Retain the local contrast of the ink dots."""
    src=lab[mask]
    a=src.copy()
    L=src[:,0]
    ref=np.float32(example['tone'])
    q=np.asarray(example['levels'],'f')
    dark,mid,high=np.percentile(L,[10,50,90])
    if not (14<dark<mid-2 and mid+2<high<99):
        return
    dt=cv2.distanceTransform(mask.astype('u1'),cv2.DIST_L2,3)[mask]
    chroma=np.linalg.norm(src[:,1:],axis=-1)
    safe=np.clip((L-5)/10,0,1)*np.clip(.76+dt/2.5,0,1)
    goal=np.interp(L,[0,6,dark,mid,high,100],[0,6,q[0],q[2],q[4],q[4]+min(11.,(100-high)*1.6)])
    a[:,0]+=(goal-L)*strength*safe
    shade=np.interp(L,[dark,mid,high],[.88,1.,1.08])
    hue=ref[1:]*np.clip(chroma[:,None]/np.maximum(np.median(chroma),1.),.4,1.35)**.6*shade[:,None]
    a[:,1:]+=(hue-a[:,1:])*safe[:,None]
    return recolour(a)


def highlights(lab,mask,levels,cover,strength=.62,knee=94,soften=0.):
    """Move a verified cover hue to the same lighting regime without darkening everything."""
    check(0<=strength<=1 and 0<=soften<=1 and 60<=knee<=99)
    if not (len(levels)==len(cover['light'])==9 and 0<levels[0] and levels[-1]<99
            and min(np.diff(levels))>.01 and min(np.diff(cover['light']))>0):
        return
    a=lab[mask].copy()
    light=a[:,0]
    curve=np.interp(light,[0.,*levels,99,100],[0.,*cover['light'],knee,100])
    if soften>0:
        local=lab[:,:,0]
        def blur(radius):
            w=mask.astype('f')
            def weighted(data):
                return cv2.GaussianBlur(data,(0,0),radius)[mask]
            return weighted(local*w)/np.maximum(weighted(w),.003)
        curve+=np.clip(blur(17)-blur(3),-10,10)*soften*np.clip((light-25)/35,0,1)
    delta=np.clip(curve-light,-49.,0.)
    a[:,0]+=delta*strength
    a[:,1:]*=1+.09*strength
    return recolour(a)


def shine(rgb,main,cover,levels,observed,data,strength=.86,depth=.62,knee=80,soften=.92):
    crop,m,lab,fringe,info=data
    if main[crop][m|fringe].any() or main.sum()<10000:
        return
    shade=rebalance(lab,m,observed,strength)
    if shade is None:
        return
    x,y,dx,dy=cv2.boundingRect(main.astype('u1'))
    tile=np.s_[y:y+dy,x:x+dx]
    secondary=highlights(linear_lab(rgb[tile]),main[tile],levels,cover,depth,knee,soften)
    if secondary is None:
        return
    pic=rgb.copy()
    pic[crop][m]=shade
    neutral=lab[fringe].copy()
    neutral[:,1:]*=.12
    if len(neutral):
        pic[crop][fringe]=recolour(neutral)
    pic[main]=secondary
    return pic


def paired(gray,a,b):
    """Require comparable heads side by side, with no strong panel border between them."""
    if a[0]>b[0]:
        a,b=b,a
    height=min(a[3],b[3])-max(a[1],b[1])
    if height<.6*max(a[3]-a[1],b[3]-b[1]) or height<150:
        return False
    if not .40<box_area(a)/box_area(b)<2.5 or not -.09*height<b[0]-a[2]<.40*height:
        return False
    y=max(a[1],b[1])
    x=max(0,a[2]-int(height*.08))
    p=gray[y:y+height,x:min(gray.shape[1],b[0]+int(height*.08))]
    if not p.size:
        return False
    # Long solid separators can be tilted. A line through the gap is a veto.
    edges=cv2.Canny(p,50,160)
    lines=cv2.HoughLinesP(edges,1,np.pi/180,threshold=max(60,int(.39*height)),
                          minLineLength=.74*height,maxLineGap=.045*height)
    return lines is None or not len(lines)


def cover_supported(note):
    ident=note.get('identity') or {}
    return (note.get('reason')=='applied' and note.get('registration',0)>=.96 and
            len(set(ident.get('pages',[])))>=6 and len(set(ident.get('face_pages',[])))>=3 and
            ident.get('score',1)<.064 and ident.get('alternative',0)>ident.get('score',1)+.022 and
            len(note.get('witness',{}).get('adjacent',[]))==2 and note.get('pixels',0)>=10000)


def relief(gray,original,graded,where):
    """Restore contrast only at source edges which were visible before a tone curve.
    No outlines are generated. Work on a distance-limited mask on the changed side.
    """
    check(gray.shape==where.shape==graded.shape[:2] and where.dtype==bool and
          original.shape==graded.shape and np.all(graded[~where]==original[~where]))
    if not where.any():
        return graded
    x,y,w,h=cv2.boundingRect(where.astype('u1'))
    tile=np.s_[max(0,y-54):y+h+54,max(0,x-54):x+w+54]
    guide=gray[tile]
    def blur(t,r):
        return cv2.GaussianBlur(t,(0,0),r)
    def edge(z,lo,hi):
        return cv2.Canny(blur(z,1.25),lo,hi)
    def kernel(d):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(d,d))
    def matches(z):
        return cv2.dilate(edge(z,50,100),kernel(5))>0
    before=cv2.cvtColor(original[tile],cv2.COLOR_RGB2GRAY)
    after=cv2.cvtColor(graded[tile],cv2.COLOR_RGB2GRAY)
    lost=(edge(guide,120,240)>0)&matches(before)&~matches(after)
    if not lost.any():
        return graded
    near=lost.astype('f')
    luminance=guide.astype('f')
    detail=np.clip((blur(luminance,1.2)-blur(luminance,4))/39.,-.5,1)
    wide=blur(cv2.dilate(near,kernel(23)),9)*.25
    local=detail*blur(cv2.dilate(near,kernel(11)),2.)
    gain=np.clip(np.maximum(0,before.astype('f')-after)*(wide+local)*.62,-14,32)
    enabled=where[tile]&(np.abs(gain)>.49)&(guide>5)
    out=graded.copy()
    out[tile][enabled]=np.rint(graded[tile][enabled].astype('f')+gain[enabled,None]).clip(0,255).astype('u1')
    return out
