"""Link repeated drawings without face tags and recover missed close-up panels."""
import cv2
import numpy as np
from . import fusion_prior as prior, fusion_materials as mat, moss_light as ml
from .press_light import exact


EQUIPMENT=('sex_toy','dildo','vibrator','object_insertion','sex_machine','dildo_riding')
POSE=('nude','completely_nude','nipples','breasts','stomach','navel','bare_shoulders',
      'thighs','ass','skin','arms','bare_arms','fat','sweat','sole','pregnant','chubby',
      'oral','fellatio','censored','muscular','bare_pectorals')
WEAR=prior.TEXTILE+('bodysuit','swimsuit','leotard','shorts','bra','pants','bikini',
                    'lingerie','stockings','jacket','gloves','cleavage','uniform','skirt')
WATCH=prior.ALLOWED|set(EQUIPMENT+POSE+WEAR+('sex','cum','saliva','blood','machinery','glowing'))


class PanelReader(prior.LocalReader):
    def __init__(self,root):
        import csv
        from .visible_traits import verify,Reader
        memo={}
        self.reader=Reader(root,memo)
        paths,self.proof=verify(root,memo)
        with paths['labels'].open(encoding='utf-8-sig',newline='') as stream:
            self.reader.index={r['name']:n for n,r in enumerate(csv.DictReader(stream)) if r['name'] in WATCH}


def separators(scan):
    data=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(scan)[0]
    groups=[[],[]]
    if data is not None:
        for x,y,r,b in data.reshape(-1,4).tolist():
            vertical=abs(y-b)>abs(x-r)
            if vertical:
                x,y,r,b=y,x,b,r
            if abs(r-x)<min(scan.shape)*.076 or abs(b-y)>abs(x-r)*.31:
                continue
            slope=(b-y)/(r-x)
            groups[int(vertical)].append((min(x,r),max(x,r),slope,y-slope*x))
    return groups


def side(lines,axis,other,extent,high):
    span=axis[1]-axis[0]
    cross=other[1]-other[0]
    value=other[int(high)]
    pivot=min(extent*(.14 if cross>.78*extent else .052),.16*cross)
    edge=0 if not high else extent
    best,rule=.035,(0.,float(edge if abs(edge-value)<pivot else value))
    for x,r,s,c in lines:
        overlap=min(axis[1],r)-max(axis[0],x)
        if overlap<.31*span:
            continue
        coords=[s*z+c for z in axis]
        centre=(coords[0]+coords[1])*.5
        # The detector gives an enclosing rectangle even for a slanted border.
        distance=abs((max(coords) if high else min(coords))-value)
        error=min(distance,abs(centre-value))
        if error>.17*cross or abs(centre-value)>.22*cross:
            continue
        score=overlap/span*(1-error/(.18*cross))
        if score>best:
            best,rule=score,(s,c)
    return rule


def regions(shape,boxes,lines):
    h,w=shape
    grid=np.full(shape,-1,np.int16)
    depth=np.full(shape,-np.inf,'f')
    polygons=[]
    for i,(l,t,r,b) in enumerate(boxes):
        borders=[side(lines[z],(l,r) if not z else (t,b),(t,b) if not z else (l,r),
                      (h,w)[z],high) for z in [0,1] for high in [False,True]]
        polygons.append(borders)
        # Intersect the four fitted half-planes, resolving overlaps by interior depth.
        margin=max(4,round(.23*min(r-l,b-t)))
        a,u,d,vv=max(l-margin,0),max(0,t-margin),min(w,r+margin),min(h,b+margin)
        y,x=np.ogrid[u:vv,a:d]
        top,down,left,right=borders
        D=np.minimum(y-(top[0]*x+top[1]),down[0]*x+down[1]-y)
        D=np.minimum(D,np.minimum(x-(left[0]*y+left[1]),right[0]*y+right[1]-x))
        score=D/max(1,min(r-l,b-t))
        here=depth[u:vv,a:d]
        take=(score>=0)&(score>here)
        grid[u:vv,a:d][take]=i
        here[take]=score[take]
    return grid,polygons


def descriptor(gray,box,mask):
    l,t,r,b=box
    detector=cv2.SIFT_create(nfeatures=1700,contrastThreshold=.027)
    points,features=detector.detectAndCompute(gray[t:b,l:r],np.uint8(mask[t:b,l:r])*255)
    return np.array([p.pt for p in points],dtype='f').reshape(-1,2)+[l,t],features


def connect(left,right,same_page=False):
    a,X=left
    b,Y=right
    if X is None or Y is None or min(len(X),len(Y))<16:
        return None
    good=[x for (x,y) in cv2.BFMatcher().knnMatch(X,Y,k=2) if x.distance<.78*y.distance]
    if len(good)<16:
        return None
    src=np.float32([a[z.queryIdx] for z in good])
    dst=np.float32([b[z.trainIdx] for z in good])
    if same_page:
        separate=np.linalg.norm(src-dst,axis=1)>32
        src,dst=src[separate],dst[separate]
        if len(src)<16:
            return None
    matrix,votes=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=5)
    if matrix is None or not np.isfinite(matrix).all():
        return None
    scale=float(np.linalg.norm(matrix[0,:2]))
    if not .67<=scale<=1.50 or matrix[0,0]<scale*.92:
        return None
    pts=src[votes.ravel()>0]
    hits=len(pts)
    if hits<16 or hits<.081*len(src):
        return None
    width,height=np.ptp(pts,axis=0)
    hull=float(cv2.contourArea(cv2.convexHull(pts)))
    if min(width,height)<64 or hull<5800:
        return None
    return dict(matrix=matrix.tolist(),inliers=hits,matched=len(src),hull=int(hull))

def evidence(gray,image,moss,fg,locked,panels,read):
    boxes=[p['rect'] for p in panels]
    grid,borders=regions(gray.shape,boxes,separators(gray))
    stats=[]
    warm=prior.skin_support(moss)
    pigment=mat.pigment(image)
    reference=mat.pigment(moss)
    useful=(gray>63)&~locked
    saturation=np.ptp(pigment,axis=2)
    delta=np.linalg.norm(pigment-reference,axis=2)
    for i,box in enumerate(boxes):
        mask=(grid==i)&useful
        count=int(mask.sum())
        item=dict(index=i,box=box,count=count,borders=borders[i],roles=[])
        stats.append(item)
        if count<max(1800,.009*gray.size):
            continue
        front=mask&(fg>.75)
        portion=front.sum()/count
        fraction=float(warm[front].mean()) if front.any() else 0.
        high=(saturation>53)&(delta>34)
        strong=float(high[mask].mean())
        item.update(foreground=round(float(portion),5),warm=round(fraction,5),excess=round(strong,5))
        if portion<.19 and strong<.115:
            continue
        tags=read(gray,box)
        item['tags']=tags
        if prior.peak(tags,prior.TINT+('no_humans','glowing'))>.62:
            continue
        if (portion>.30 and prior.peak(tags,('nude','completely_nude'))>.59 and
            prior.peak(tags,('nipples','breasts','navel','bare_pectorals'))>.6 and
            prior.peak(tags,WEAR)<.32):
            if .14<fraction<.64:
                item['roles'].append('recheck-skin')
            if fraction>.73:
                item['roles'].append('warm-reference')
        if portion<.095 and strong>.115:
            if (prior.peak(tags,EQUIPMENT)>.40 and prior.peak(tags,prior.DETAIL)>.32):
                item['roles'].append('equipment')
            if (prior.peak(tags,('oral','fellatio'))>.58 and prior.peak(tags,prior.DETAIL)>.68):
                item['roles'].append('oral')
    return grid,stats


def ref_hint(gray,image,moss,fg,blocked,grid,index):
    use=(grid==index)&(fg>.83)&(gray>77)&~blocked
    warm=use&prior.skin_support(moss)&prior.skin_support(image)
    if warm.sum()<.46*max(1,use.sum()):
        return None
    tone=mat.med(mat.pigment(image[warm]))
    if (tone[0]<14 or np.ptp(tone)<29 or np.ptp(tone)>93):
        return None
    return dict(shape=list(gray.shape),tint=tone.tolist(),present=warm)


def correct_body(gray,image,moss,fg,protected,seg,hair,mask,reference,transform):
    """Use spatial agreement as a vote; never warp or borrow another illustration."""
    matrix=np.asarray(transform['matrix'],'f')
    consistent=cv2.warpAffine(np.uint8(reference['present']),matrix,gray.shape[::-1],
                              flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0
    support=mask&~protected&(fg>.80)&(hair==0)&(gray>52)
    support&=~np.isin(seg,[3,4,5,6,7,8,9,10]).any(0)
    y=ml.luma(image)
    r,g,b=cv2.split(moss.astype('f'))
    mild=(r-g<17)&(r-b<18)&(b-r<43)&(g-r<25)&(y>62)
    patch=support&mild
    common=patch&consistent
    if (common.sum()<max(1350,.054*support.sum()) or common.sum()<.36*max(patch.sum(),1)):
        return None
    # Keep a continuous surface across screen tones and fine white marks.
    components=prior.disks(patch,9)
    count,labels=cv2.connectedComponents(np.uint8(components),connectivity=8)
    number=np.bincount(labels[patch],minlength=count)
    witness=np.bincount(labels[common],minlength=count)
    accept=(number>.014*support.sum())&(witness>.30*number)
    region=accept[labels]&support
    local=support&prior.skin_support(moss)&(y>96)&(y<219)
    if region.sum()<.04*mask.sum() or local.sum()<.035*mask.sum():
        return None
    tint=np.float32(reference['tint'])
    own=mat.med(mat.pigment(image[local]))
    if (own@tint < .85*np.linalg.norm(own)*np.linalg.norm(tint)):
        return None
    tone=.69*tint+.31*own
    strength=(1-mat.ramp(r-g,7,22))*(1-mat.ramp(r-b,6,28))
    strength*=mat.ramp(y,54,102)*(1-mat.ramp(y,226,255)*.69)
    strength*=mat.ramp(fg,.80,.98)*mat.ramp(gray.astype('f'),52,89)
    strength*=1-mat.ramp(b-r,32,55)
    strength*=1-mat.ramp(g-r,12,31)
    chosen=region&(strength>.012)
    old=mat.pigment(image[chosen])
    # Keep reflection and form from this page, with the matched pigment in mid-tones.
    target=tone[None,:]*(.86+.15*mat.ramp(y[chosen,None],95,190))
    pigment=old+(target-old)*(.94*strength[chosen,None])
    return chosen,pigment,dict(hue=tone.tolist(),linked_pixels=int(common.sum()))


def recover_panel(gray,image,moss,locked,mask,anchor=None):
    """When the figure detector misses the panel, avoid background colour on the object."""
    chosen=mask&~locked&(gray>52)
    raw=mat.pigment(moss[chosen])
    old=mat.pigment(image[chosen])
    saturation=np.ptp(raw,axis=1)
    # Compatible vivid details can retain some of the first print. Low-chroma metal
    # receives no colour from an unrelated saturated background.
    agree=np.sum(raw*old,axis=1)/np.maximum(1,np.linalg.norm(raw,axis=1)*np.linalg.norm(old,axis=1))
    gain=1.36-.32*mat.ramp(saturation,36,80)
    target=raw*gain[:,None]
    carry=mat.ramp(agree,.62,.97)*mat.ramp(saturation,10,26)*.23
    target+=(old-target)*carry[:,None]
    if anchor is not None:
        # Distinguish warm surfaces from neutral hardware. Chroma comes from
        # nearby body evidence; no other drawing is substituted into this panel.
        r,g,b=raw.T
        warm=mat.ramp(r-g,7,21)*mat.ramp(r-b,5,21)
        warm*=mat.ramp(ml.luma(moss)[chosen],63,133)*(1-mat.ramp(saturation,38,61))
        target+=(np.asarray(anchor,'f')-target)*(.59*warm[:,None])
    amount=mat.ramp(gray[chosen].astype('f'),52,85)
    pigment=old+(target-old)*amount[:,None]
    return chosen,pigment,dict(neutral=int((saturation<15).sum()))


def put(image,result,job):
    chosen,pigment,log=job
    y=ml.luma(image)[chosen,None]
    result[chosen]=exact(ml.gamut_map(y,pigment[:,None,:]),y)[:,0]
    return dict(log,changed=int(np.any(result[chosen]!=image[chosen],axis=1).sum()))

def wall_alignment(data,i,other,j):
    """Require the same scan layout and matching gradients in the unoccupied background."""
    a,b=data['gray'],other['gray']
    if a.shape!=b.shape:
        return None
    h,w=a.shape
    def free(page,k):
        return (page['grid']==k)&(page['fg']<.10)&~page['keep']
    left=free(data,i)
    right=free(other,j)
    if min(left.sum(),right.sum())<.052*a.size:
        return None
    rows=np.nonzero(left.any(1))[0]
    second=np.nonzero(right.any(1))[0]
    if min(np.ptp(rows),np.ptp(second))<.23*h:
        return None
    start=int(second[0]-rows[0])
    x,y=[cv2.Sobel(z,cv2.CV_32F,1,0) for z in (a,b)]
    best=None
    for dy in range(start-10,start+11):
        u,v=max(0,-dy),min(h,h-dy)
        if v-u<.23*h:
            continue
        r,c=np.nonzero(left[u:v:2,::2]&right[u+dy:v+dy:2,::2])
        if len(r)<.0075*a.size or np.ptp(c)*2<.58*w:
            continue
        r,c=u+r*2,c*2
        l=x[r,c]
        z=y[r+dy,c]
        score=float((l*z).sum()/max(1.,np.linalg.norm(l)*np.linalg.norm(z)))
        if score>.60 and (not best or score>best[0]):
            best=score,dy
    return best


def room(image,result,data,index,other,partner,peer):
    """Retain local light. Only reconcile colours if two matching walls independently agree."""
    left=wall_alignment(data,index,data,other)
    right=wall_alignment(data,index,partner,peer)
    if not left or not right:
        return None
    valid=(data['grid']==index)&(data['fg']<.13)&~data['keep']&(data['gray']>52)
    proposal=[]
    accepted=valid.copy()
    for page,i,(_,dy) in [(data,other,left),(partner,peer,right)]:
        source=(page['grid']==i)&(page['fg']<.16)&~page['keep']&(page['gray']>52)
        dest=np.roll(source,-dy,axis=0)
        if dy>0:
            dest[-dy:]=False
        if dy<0:
            dest[:-dy]=False
        accepted&=dest
        proposal.append(np.roll(mat.pigment(page['image']),-dy,axis=0))
    one,two=proposal
    accepted&=np.linalg.norm(one-two,axis=2)<30
    if accepted.sum()<.14*valid.sum():
        return None
    basis=mat.pigment(image)
    sigma=min(image.shape[:2])*.015
    denom=mat.blur(accepted.astype('f'),sigma)
    change=mat.blur((.5*(one+two)-basis)*accepted[...,None],sigma)
    change/=np.maximum(denom,.01)[...,None]
    amount=mat.ramp(denom,.13,.61)*valid*.74
    amount*=mat.ramp(data['gray'].astype('f'),52,101)
    used=amount>.05
    if not used.any():
        return None
    delta=change[used]
    delta*=np.minimum(1,46/np.maximum(np.linalg.norm(delta,axis=1),1.))[:,None]
    return put(image,result,(used,basis[used]+delta*amount[used,None],
                             dict(agreements=[list(left),list(right)],common=int(accepted.sum()))))
