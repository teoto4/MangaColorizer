"""Choose an existing colour source locally when a drawing contradicts a colour donor."""
import csv
import cv2
import numpy as np
from . import visible_traits as traits, fusion_materials as mat, moss_light as ml
from .press_light import exact


DETAIL=('anus','pussy','penis','testicles','nipples')
SURFACE=('thighs','ass','lower_body','nude','back','legs')
TEXTILE=('shirt','suit','jacket','clothes','dress','underwear','panties','uniform','gloves','shoes','sweater','armor')
TINT=('green_skin','green_theme','colored_skin','green_shirt','green_dress','blue_skin','monster_girl','colored_sclera')
CONTEXT=('face','portrait','close-up','no_humans','mosaic_censoring','pubic_hair','breasts')
ALLOWED=set(DETAIL+SURFACE+TEXTILE+TINT+CONTEXT)


class LocalReader:
    """A private vocabulary. The character profiles and global tagger are untouched."""
    def __init__(self,root):
        cache={}
        self.reader=traits.Reader(root,cache)
        paths,self.proof=traits.verify(root,cache)
        with paths['labels'].open(encoding='utf-8-sig',newline='') as stream:
            self.reader.index={r['name']:n for n,r in enumerate(csv.DictReader(stream)) if r['name'] in ALLOWED}
        if not set(DETAIL)<=self.reader.index.keys():
            raise ValueError('Missing labels for material arbitration')

    def __call__(self,scan,rect):
        l,t,r,b=rect
        data=self.reader.observe(traits.Image.fromarray(scan[t:b,l:r]))
        return {k:round(p,4) for k,p in data.items() if p>=.03}


def disks(mask,size):
    return cv2.dilate(np.uint8(mask),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size)))>0


def groups(seed,max_count=5):
    """Use only the strongest conflicts. Geometric support still comes from the source grid."""
    scale=min(seed.shape)
    min_area=max(65,round(seed.size*.00012))
    if int(seed.sum())<min_area:
        return
    n,ids,stats,_=cv2.connectedComponentsWithStats(np.uint8(disks(seed,2*max(3,round(scale*.006))+1)),connectivity=8)
    count=np.bincount(ids[seed],minlength=n)
    for i in np.argsort(-count)[:max_count]:
        if i==0 or count[i]<min_area:
            break
        l,t,w,h,area=map(int,stats[i])
        if min(w,h)<10:
            continue
        coords=np.nonzero((ids[t:t+h,l:l+w]==i)&seed[t:t+h,l:l+w])
        y,x=[int(np.median(c)) for c in coords]
        dist=(coords[0]-y)**2+(coords[1]-x)**2
        k=np.argmin(dist)
        y,x=t+int(coords[0][k]),l+int(coords[1][k])
        yield dict(center=[x,y],rect=[l,t,l+w,t+h],count=int(count[i])),(ids==i)&seed


def window(shape,center,fraction):
    h,w=shape
    side=round(min(w,h)*fraction)
    x,y=center
    l=min(max(0,x-side//2),w-side)
    t=min(max(0,y-side//2),h-side)
    return [l,t,l+side,t+side]


def peak(data,terms):
    return max(data.get(k,0) for k in terms)


def decide(first,second):
    detail=[peak(z,DETAIL) for z in (first,second)]
    body=[peak(z,SURFACE) for z in (first,second)]
    cloth=[peak(z,TEXTILE) for z in (first,second)]
    if max(peak(z,TINT+('no_humans',)) for z in (first,second))>.53:
        return None
    if any(max(first.get(k,0),second.get(k,0))>.58 and
           min(first.get(k,0),second.get(k,0))>.22 for k in DETAIL) and max(cloth)<.61:
        return 'anatomy'
    if min(body)>.55 and max(body)>.77 and max(cloth)<.32 and max(detail)>.19:
        return 'surface'
    return None


def skin_support(moss):
    r,g,b=cv2.split(moss.astype('f'))
    return (r>72)&(r>g+11)&(r>b+8)&(g>27)&(g-b>-23)&(g-b<49)&(r-g<124)


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=2,keepdims=True),1.)


def cos(a,b):
    return (unit(a)*unit(b)).sum(axis=2)


def conflict(gray,moss,flux,fg,body,seg,locked,hair):
    skin=skin_support(moss)
    blocked=locked|(gray<=52)|(fg<.78)|(hair>0)|np.isin(seg,[3,4,5,6,7,8,9,10]).any(0)
    # A tag has no right to create a foreground figure where none was found.
    parsed=np.isin(seg,[1,2]).any(0)
    inside=skin&~blocked&((body>.43)|parsed)
    m,f=mat.pigment(moss),mat.pigment(flux)
    delta=np.linalg.norm(f-m,axis=2)
    strength=np.ptp(f,axis=2)
    contrary=(cos(m,f)<.43)&(strength>28)&(delta>34)
    seed=inside&contrary&(gray>73)
    return seed,inside


def discover(gray,moss,flux,fg,body,seg,locked,hair,read):
    seed,_=conflict(gray,moss,flux,fg,body,seg,locked,hair)
    findings=[]
    for group,_ in groups(seed):
        boxes=[window(gray.shape,group['center'],s) for s in (.34,.58)]
        tags=[read(gray,z) for z in boxes]
        group.update(boxes=boxes,tags=tags,role=decide(*tags),status='hypothesis')
        findings.append(group)
    return findings


def gain_map(mask,radius):
    # Feather only towards the accepted surface. Final locks are applied again.
    dist=cv2.distanceTransform((~mask).astype('uint8'),cv2.DIST_L2,5)
    return 1-mat.ramp(dist,radius*.14,radius)


def match_regions(seed,records):
    table={tuple(r['center']):r for r in records}
    if len(table)!=len(records):
        raise ValueError('Duplicate conflict observation')
    for props,area in groups(seed):
        old=table.pop(tuple(props['center']),None)
        if (not old or old['rect']!=props['rect'] or old['count']!=props['count'] or
                old['role']!=decide(*old['tags'])):
            raise ValueError('Conflict observations do not match colour donors')
        yield old,area
    if table:
        raise ValueError('Stale conflict observations')


def textile_conflicts(gray,moss,flux,image,lock,fg,seg,labels,directions,read,boxes):
    """Check a recurrent alien hue over neutral textiles, using only original-page evidence."""
    proposals=[]
    if not directions:
        return proposals
    m,f,current=[mat.pigment(x) for x in (moss,flux,image)]
    pale=(np.ptp(m,axis=2)<25)&(ml.luma(moss)>139)
    sealed=lock|(labels>0)|np.isin(seg,[1,2,3,4,5,6,7,8,9]).any(0)
    valid=pale&(fg>.68)&~sealed&(gray>52)
    visible=(np.ptp(current,axis=2)>26)&(np.ptp(f,axis=2)>53)&(cos(f,current)>.83)
    for direction in directions:
        like=unit(f)@direction
        seed=(like>.941)&visible&valid
        for location,region in groups(seed,2):
            if location['count']<max(.0017*gray.size,650):
                continue
            x,y=location['center']
            panels=[b for b in boxes if b[0]<=x<b[2] and b[1]<=y<b[3]]
            if not panels:
                continue
            box=min(panels,key=lambda b:(b[2]-b[0])*(b[3]-b[1]))
            l,t,r,b=box
            roi=np.zeros_like(valid)
            roi[t:b,l:r]=True
            if (r-l)*(b-t)>.28*gray.size or (region&roi).sum()<.92*region.sum():
                continue
            tags=read(gray,box)
            if peak(tags,TEXTILE)<.39 or peak(tags,TINT)>.19 or peak(tags,DETAIL)>.28:
                continue
            # The reference donor must support both a neutral highlight and a differently
            # shaded fold. A green background or saturated garment in MOSS vetoes the change.
            area=roi&(fg>.47)&(gray>52)&(like>.76)&~sealed
            hues=unit(m)@direction
            if ((hues>.79)&(np.ptp(m,axis=2)>25)&area).sum()>.044*max(1,area.sum()):
                continue
            support=region&roi
            values=gray[support]
            if np.ptp(np.percentile(values,(5,95)))<36 or np.median(values)<165:
                continue
            reach=gain_map(support,max(10,min(gray.shape)*.018))
            clean=(roi&(fg>.30)&~sealed&(gray>52)&(np.ptp(m,axis=2)<35)&(ml.luma(moss)>78))
            transfer=np.clip((current@direction)/20,0,1)
            mask=reach*clean*transfer*mat.ramp(like,.40,.83)
            # Reflected colour may extend past the donor boundary, especially on a crease.
            # Accept a disconnected fold only inside this panel's neutral clothing.
            tint=mat.med(current[support])
            tag=tint/max(np.linalg.norm(tint),1.)
            residue=current-m
            aligned=unit(residue)@tag
            spill=roi&~sealed&(gray>52)&(np.ptp(m,axis=2)<30)&(ml.luma(moss)>33)
            spill&=(fg>.81)|((fg>.45)&np.isin(seg,[10,11]).any(0))
            close=gain_map(support,max(40,min(gray.shape)*.098))
            amount=mat.ramp(residue@tag,7,23)*mat.ramp(aligned,.53,.88)
            mask=np.maximum(mask,spill*amount*close)
            proposals.append((mask,dict(location,role='fabric',status='hypothesis',tags=tags)))
    return proposals



def residual(gray,moss,flux,current,fg,body,seg,labels,locked,support):
    """Where the released colour still follows an incompatible donor on the body.
    Permit neutral MOSS half-tones inside a verified conflict, never hallucinate a tint.
    """
    src,other,shown=[mat.pigment(x) for x in (moss,flux,current)]
    error=shown-src
    delta=other-src
    shift=np.linalg.norm(error,axis=2)
    amount=mat.ramp(shift,9,21)*mat.ramp(cos(error,delta),.28,.78)
    alien=(cos(shown,src)<.50)|(np.ptp(src,axis=2)<19)
    cool=(shown[:,:,0]<np.maximum(shown[:,:,1],shown[:,:,2])-2)
    strength=np.ptp(shown,axis=2)
    # A legitimate warm highlight, a reddish shadow or a neutral bit of gloss is not a spill.
    visible=amount*mat.ramp(strength,8,21)*mat.ramp(gray.astype('f'),52,78)
    visible*=alien|cool
    neutral=(np.ptp(src,axis=2)<34)&(ml.luma(moss)>36)
    neutral&=(fg>.80)&(body>.70)&(labels==0)&~locked&(gray>52)
    neutral&=~np.isin(seg,[3,4,5,6,7,8,9,10]).any(0)
    direct=neutral&(np.ptp(other,axis=2)>24)&(cos(src,other)<.37)
    # A saturated spill can be blurred past the donor boundary by the first blend.
    # This extension needs the same direction, a strong local seed and a connected island.
    weak=neutral&(np.ptp(src,axis=2)<24)&(np.ptp(shown,axis=2)>13)
    weak&=(cos(src,shown)<.42)&(shift>14)&cool
    return visible,support|direct,other,weak,unit(shown)


def spill_mask(area,weak,shown,direction,gray):
    aligned=shown@direction
    leak=weak&(aligned>.66)
    close=disks(area,15)
    if (leak&close).sum()<max(24,.00003*gray.size):
        return np.zeros_like(gray,'f')
    _,parts,stats,_=cv2.connectedComponentsWithStats(leak.astype('uint8'),connectivity=8)
    hits=np.unique(parts[close&leak])
    keep=hits[stats[hits,4]<.066*gray.size]
    # Do not let a proposal chase a tint across the whole illustration.
    linked=np.isin(parts,keep)&leak
    dist=cv2.distanceTransform((~area).astype('uint8'),cv2.DIST_L2,5)
    upper=max(35,min(gray.shape)*.18)
    return (linked*(1-mat.ramp(dist,.66*upper,upper))*mat.ramp(aligned,.66,.85)*
            mat.ramp(gray.astype('f'),52,69))


def near_body(area,allow,radius):
    """Follow a coloured surface close to accepted pixels without crossing a gutter."""
    around=gain_map(area,radius)
    zone=allow&(around>0)
    _,parts=cv2.connectedComponents(zone.astype('uint8'),connectivity=8)
    hits=np.unique(parts[area])
    return around*zone*np.isin(parts,hits[hits!=0])



def whole_islands(image,moss,weight,gray,locked,labels):
    """Reject partial edits that would leave a different colour on the same broad fold."""
    if not weight.any():
        return weight
    shown,src=[mat.pigment(x)for x in (image,moss)]
    r,g,b=cv2.split(shown)
    clash=(np.maximum(g,b)>r+1)&(np.ptp(shown,axis=2)>14)
    clash&=(np.linalg.norm(shown-src,axis=2)>11)&(np.ptp(src,axis=2)<42)
    valid=(gray>52)&(labels==0)&~locked
    shapes=disks(clash&valid,7)
    n,parts=cv2.connectedComponents(np.uint8(shapes),connectivity=8)
    total=np.bincount(parts[clash&valid],minlength=n)
    changed=np.bincount(parts[clash&valid&(weight>.02)],minlength=n)
    veto=(total>=max(180,.0004*gray.size))&(changed<.48*total)
    return np.where(disks(veto[parts],9),0.,weight)


def arbitration(gray,moss,flux,current,fg,body,seg,locked,labels,records,read,panels,faces=()):
    """Restore observed MOSS chroma, retaining light, text and high-contrast ink."""
    seed,support=conflict(gray,moss,flux,fg,body,seg,locked,labels)
    weight=np.zeros_like(gray,'f')
    directions=[]
    moves=[]
    exclude=[]
    src=mat.pigment(moss)
    fields=None
    for record,area in match_regions(seed,records):
        if not record['role']:
            continue
        center=record['center']
        radius=max(13,round(min(gray.shape)*.069))
        # A page-wide cast may be the actual light of the scene.
        if record['count']>.094*gray.size:
            continue
        if fields is None:
            fields=residual(gray,moss,flux,current,fg,body,seg,labels,locked,support)
        amount,allowed,other,weak,shown=fields
        inside=near_body(area,allowed if record['role']=='anatomy' else support,radius)
        vote=inside*amount
        tint=mat.med(other[area])
        direction=tint/max(np.linalg.norm(tint),1.)
        strong=(record['count']>max(1200,.002*gray.size) and mat.chroma(tint)>37 and
                min(peak(t,DETAIL) for t in record['tags'])>.66)
        if strong:
            np.maximum(vote,spill_mask(area,weak,shown,direction,gray),out=vote)
        if (vote>.4).sum()>=max(18,.000033*gray.size):
            np.maximum(weight,vote,out=weight)
            moves.append(dict(center=center,role=record['role'],proposed=int((vote>.5).sum())))
        for h in faces:
            x,y,r,b=h['head']
            if h['score']<.64 and np.mean(inside[y:b,x:r]>.5)>.39:
                exclude.append(dict(rect=h['head'],reason='incompatible-local-evidence'))
        # Blue fabric on recurring uniforms is common. Only transfer the independently
        # verified yellow-green failure to a neutral garment in a different panel.
        if strong and tint[1]>tint[0]+8 and tint[1]>tint[2]+26:
            if not any(direction@prev>.82 for prev in directions):
                directions.append(direction)
    weight=whole_islands(current,moss,weight,gray,locked,labels)
    if (weight>.4).sum()<max(24,gray.size*.00028):
        weight.fill(0)
    clothing=np.zeros_like(gray,'f')
    for mask,meta in textile_conflicts(gray,moss,flux,current,locked,fg,seg,labels,directions,read,panels):
        np.maximum(clothing,mask,out=clothing)
        moves.append(meta)
    active=np.maximum(weight,clothing)
    active[locked|(gray<=52)]=0
    use=active>.02
    result=current.copy()
    if use.any():
        lum=ml.luma(current)[use,None]
        tint=mat.pigment(current[use])
        mix=tint+(src[use]-tint)*active[use,None]
        result[use]=exact(ml.gamut_map(lum,mix[:,None,:]),lum)[:,0]
    changed=np.any(result!=current,axis=2)
    if np.any(changed&(locked|(gray<=52))) or not np.array_equal(ml.luma(current),ml.luma(result)):
        raise ValueError('Arbitration changed the drawing or shading')
    kinds=np.zeros_like(gray,'uint8')
    kinds[changed&(weight>0)]=1
    kinds[changed&(clothing>0)]=2
    return result,kinds,dict(moves=moves,recheck_faces=exclude,
                  body_pixels=int((kinds==1).sum()),textile_pixels=int((kinds==2).sum()))
