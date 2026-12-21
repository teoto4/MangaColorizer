"""Material disputes. Inspect the original at the disagreement, never repaint a panel."""
import re
import cv2
import numpy as np
from PIL import Image
import semantic as s
import registration as reg
from review import lab, unit

def bounded(a,mask,alpha,target):
    # Bright paper has little chroma headroom. Reduce saturation towards
    # neutral until the result fits instead of leaving islands of the old hue.
    before=cv2.cvtColor(a,cv2.COLOR_RGB2LAB)
    dest=before.copy()
    ab=before[:,:,1:].astype('f')-128
    goal=ab+(target-ab)*alpha[:,:,None]
    changed=(alpha>.015)&~mask
    result=a.copy()
    for level in (1.,.82,.64,.46,.28,.14):
        if not changed.any():break
        dest[:,:,1:]=np.rint(128+goal*level).clip(0,255)
        candidate=cv2.cvtColor(dest,cv2.COLOR_LAB2RGB)
        ok=changed&(cv2.absdiff(cv2.cvtColor(candidate,cv2.COLOR_RGB2LAB)[:,:,0],before[:,:,0])<=3)
        result[ok]=candidate[ok]
        changed&=~ok
    return result

PROBE="""This is a grayscale manga drawing. A red circle marks a surface. What material is INSIDE the small red ring? Trace the outline and any garment seams. If you see a shirt, sleeve, dress, coat, trousers or other clothing over the body answer cloth. Ignore all text. First word must be one category: skin, cloth, hair, background, object, unclear. Then name the exact part in two words."""
LOCAL='One continuous material on each surface. Distinguish bare skin from clothing by the original outlines. Natural warm complexion on visible faces, hands, torso and limbs. Only color existing garments, no added fabric, no cold color cast on skin. Preserve original shadows.'
CHECK='Natural warm peach skin. Uninterrupted skin tones across all parts of each figure, same warm coloring and delicate shading. Preserve existing clothes and boundaries. No new garments.'
CONTEXT='Look at this monochrome drawing. Name the largest visible surface or the main subject in three English words. On a second line choose one label for that subject: exposed skin, clothed figure, paper, object, face, background, unclear. A person holding a large item is classified by the item. Focus on the central body if visible. Ignore the lettering.'

def agrees(text):
    return 'exposed skin' in text.lower() and not re.search(
        r'\b(paper|clothed|cloth|shirt|sleeve|paperwork|document|sweater|dress|object|jacket|trousers|pants)\b',text.lower())

def windows(panels):
    # A detector can split a tall figure in half down the middle. Rejoin
    # overlapping narrow views only for inference; never move any ink.
    seen=set()
    for i,r in enumerate(panels):
        if i in seen:continue
        l,t,x,b=r
        indices=[i]
        if (b-t)>1.65*(x-l):
            for j,(u,v,w,h) in enumerate(panels):
                if j==i or j in seen or h-v<1.6*(w-u):continue
                if max(t,v)+.85*max(b-t,h-v)>min(b,h):continue
                overlap=min(x,w)-max(l,u)
                if .025*min(w-u,x-l)<overlap<.44*min(w-u,x-l):
                    indices.append(j)
                    seen.add(j)
                    r=[min(l,u),min(t,v),max(x,w),max(b,h)]
                    break
        seen.add(i)
        yield indices,list(r)

def warm(ab):
    a,b=ab.transpose(2,0,1)
    return (a>4)&(b>4)&(b<36)&(a>.37*b)&(a<42)

def unusual(ab):
    a,b=ab.transpose(2,0,1)
    return (b<-4)|(a<-4)|((b>28)&(a<3))|((b<4)&(a<14))

def candidates(g,a,mask,panels,rects,frames):
    picks=[]
    color=lab(a)
    for ids,r in windows(panels or [(0,0,g.shape[1],g.shape[0])]):
        if s.area(r)<g.size*.07 or min(r[2]-r[0],r[3]-r[1])<172:continue
        if not any(s.intersection(r,b)>.19*s.area(r) for b in rects):continue
        if any(frames.get(i,{}).get('light') in ('night','sunset') for i in ids):continue
        ab=s.crop(color,r)
        valid=~s.crop(mask,r)&(s.crop(g,r)>100)
        bad=unusual(ab)&valid
        if bad.sum()<max(800,.028*bad.size):continue
        frac=warm(ab)[valid].mean()
        if frac<.025 and np.mean(ab[:,:,0][valid]<-4)<.05:continue
        # A tiny intensity fluctuation on a large white sheet should not
        # outrank a concentrated dispute on an overlapping figure.
        score=int(bad.sum()*(.65+bad.mean()))
        picks.append((score,ids,r))
    return sorted(picks,reverse=True)

def classify(raw,x,y,side,folder):
    l,t=max(0,x-side),max(0,y-side)
    marked=cv2.cvtColor(raw[t:y+side,l:x+side],cv2.COLOR_GRAY2RGB)
    cv2.circle(marked,(x-l,y-t),max(10,side//14),(255,0,0),max(3,side//55))
    folder.mkdir()
    resp=s.vision(marked,folder,PROBE).lower().strip(' *\n')
    return resp.split()[0].strip(',:.*') if resp else 'unknown'

def patches(g,base,alts,mask,net,folder,note):
    before=lab(base)
    valid=~mask&(g>80)
    after=[lab(alt) for alt in alts]
    votes=[warm(v)&(unit(v-before)>12) for v in after]
    bad=unusual(before)&valid
    both=votes[0]&votes[1]
    core=bad&both
    note['joint']=int(core.sum())
    if core.sum()<max(500,.006*g.size):return base
    first=s.segment(net,g)
    second=s.segment(net,g[:,::-1])[:,::-1]
    # The parser can miss skin in foreshortened views. A garment or hair
    # observed on the unpainted drawing still vetoes the correction.
    veto=np.isin(first,[3,10])|np.isin(second,[3,10])
    core&=~veto
    # Hard intersections alone left islands of discolouration across the
    # highlights. Grow only along the same cast, with support in the new views.
    def support(ab):
        x,y=ab.transpose(2,0,1)
        return (y>1)&(y<43)&(x<46)&(x>-10)&(x+y>6)
    near=[support(v) for v in after]
    smooth=lambda a:cv2.boxFilter(a.astype('f'),-1,(19,19))
    cool=(before[:,:,0]<4)|(before[:,:,1]<6)
    band=(near[0]&near[1])|((smooth(near[0]|near[1])>.68)&(near[0]|near[1]))
    rough=(cool&band&~veto)|core
    connected=cv2.morphologyEx(rough.astype('uint8'),cv2.MORPH_CLOSE,np.ones((19,19),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(connected)
    keep=np.zeros_like(mask)
    note['regions']=[]
    for i in sorted(range(1,count),key=lambda j:-stats[j,4])[:3]:
        region=(labels==i)&core
        if region.sum()<max(320,.0035*g.size):continue
        _,_,w,h,_=stats[i]
        # Center the marker on an actual interior pixel, not a hollow centroid.
        dist=cv2.distanceTransform(np.pad(region.astype('uint8'),1),cv2.DIST_L2,3)[1:-1,1:-1]
        y,x=map(int,np.unravel_index(dist.argmax(),dist.shape))
        side=max(180,int(max(w,h)*1.25))
        kind=classify(g,x,y,side,folder/f'probe_{i}')
        note['regions'].append(dict(center=[x,y],pixels=int(region.sum()),kind=kind))
        if kind=='skin' and region.sum()>min(.025*(labels==i).sum(),.012*g.size):keep|=(labels==i)&rough
    if not keep.any():return base
    # Allow only a short feather into neighbouring colour gradients.
    distance=cv2.distanceTransform((~keep).astype('uint8'),cv2.DIST_L2,3)
    alpha=np.clip((16-distance)/12,0,1)
    # Prefer the high resolution view in the highlights, but avoid a new cold
    # patch if only one variant managed to keep the surface consistent.
    preferred=.85 if (near[0]&bad).sum()>1.14*(near[1]&bad).sum() else .2
    ratio=np.where(near[0]&~near[1],1.,np.where(near[1]&~near[0],0.,preferred))
    weight=cv2.GaussianBlur(ratio.astype('f'),(11,11),2.5)
    target=after[1]+(after[0]-after[1])*weight[:,:,None]
    alpha*=np.clip((unit(before-target)-3)/10,0,1)
    alpha=cv2.GaussianBlur(alpha,(9,9),2.)
    edge=cv2.distanceTransform(np.pad((~mask).astype('uint8'),1),cv2.DIST_L2,3)[1:-1,1:-1]
    alpha*=np.minimum(edge/1.2,1.)
    alpha[mask|veto|(g<=44)]=0
    result=bounded(base,mask,alpha*.97,target)
    note['changed']=int(np.any(result!=base,axis=2).sum())
    return result

def guarded(mask,state):
    protected=mask.copy()
    for area in state.get('guide',{}).get('areas',[]):
        if area['kind']=='keep':s.crop(protected,area['rect'])[:]=True
    return protected

def around(box,shape):
    x,y,u,v=box
    pad=max(112,int(.40*max(u-x,v-y)))
    return [max(0,x-pad),max(0,y-pad),min(shape[1],u+pad),min(shape[0],v+pad)]

def confirmed(g,base,alts,mask):
    """The reader confirmed the material, not the hue or the extent of the error."""
    before=lab(base)
    a,b=before.transpose(2,0,1)
    suspect=np.maximum(np.clip((13-b)/11,0,1),np.clip((5-a)/9,0,1))
    suspect=np.maximum(suspect,np.clip((b-31)/16,0,1)*np.clip((22-a)/15,0,1))
    support=[]
    tones=[]
    for alt in alts:
        ab=lab(alt)
        x,y=ab.transpose(2,0,1)
        # A shaded surface can have a peach core but almost yellow highlights.
        # A strict red-channel cutoff left the original blue in those highlights.
        core=(x>0)&(y>0)&(x+y>8)&(x<49)&(y<41)&(x>.22*y)
        plausible=core|((x>-10)&(y>1)&(y<44)&(x<48)&(x+y>5))
        # A single well-aligned alternative can resolve a confirmed surface,
        # but tiny islands of colour in that alternative are weak evidence.
        score=cv2.blur(plausible.astype('f'),(17,17))*plausible
        if core.mean()<.025:score[:]=0
        support.append(score)
        tones.append(ab)
    def smooth(a):return cv2.GaussianBlur(a,(21,21),4.5)
    total=support[0]+support[1]
    mass=sum(t*w[:,:,None] for t,w in zip(tones,support))
    # Interpolate short gaps in the chroma estimate, never across the selection.
    target=(mass+.40*smooth(mass))/np.maximum((total+.40*smooth(total))[:,:,None],.001)
    edge=cv2.distanceTransform(np.pad(np.ones_like(g),1),cv2.DIST_L2,3)[1:-1,1:-1]
    alpha=cv2.GaussianBlur(suspect,(9,9),2.2)*np.minimum(1,smooth(total)*1.5)*np.minimum(1,edge/10.)
    alpha*=np.clip((unit(before-target)-3)/8.,0,1)
    return bounded(base,mask|(g<=44),alpha*.98,target)

def reader_checks(g,result,mask,state,tmp,flux,merge,seed,stop,notes):
    for n,area in enumerate(state.get('guide',{}).get('areas',[])):
        if stop():break
        if area['kind']!='skin':continue
        box=area['rect']
        r=around(box,g.shape)
        note=dict(user_area=n,rect=r,box=box,renders=[],changed=0)
        notes.append(note)
        local=s.crop(mask,box)
        if local.all():continue
        gray=s.crop(g,r)
        base=s.crop(result,box)
        folder=tmp/f'reader_{n}'
        folder.mkdir()
        try:
            alts=[]
            for k,(prompt,side) in enumerate(((LOCAL,896),(CHECK,1024))):
                if stop():return
                sub=folder/str(k)
                sub.mkdir()
                raw,alignment=reg.align(gray,flux(gray,sub,prompt,side,seed))
                note['renders'].append(dict(side=side,alignment=alignment,prompt=prompt))
                if alignment['selected']<.70:break
                alt=merge(gray,raw,False)
                Image.fromarray(alt).save(sub/'alt.png')
                alts.append(s.crop(alt,[value-r[i%2] for i,value in enumerate(box)]))
            if len(alts)!=2:continue
            revised=confirmed(s.crop(g,box),base,alts,local)
            changes=np.any(revised!=base,axis=2)
            Image.fromarray(changes).save(folder/'patch.png')
            note['changed']=int(changes.sum())
            base[:]=revised
        except Exception as exc:
            note['error']=str(exc)

def resolve(g,a,mask,panels,state,tmp,flux,merge,seed,limit,stop=lambda:False):
    result=a.copy()
    mask=guarded(mask,state)
    net=None
    notes=state['material_checks']=[]
    frames=state.get('frames',{})
    options=candidates(g,a,mask,panels,state['rects'],frames)
    for n,(priority,ids,r) in enumerate(options[:limit]):
        if stop():break
        note=dict(panels=ids,rect=r,priority=priority,renders=[],changed=0)
        notes.append(note)
        folder=tmp/f'materials_{n}'
        folder.mkdir()
        gray=s.crop(g,r)
        base=s.crop(result,r)
        local=s.crop(mask,r).copy()
        for i,b in enumerate(panels):
            if i in ids or not s.intersection(r,b):continue
            x,y=r[:2]
            local[max(0,b[1]-y):b[3]-y,max(0,b[0]-x):b[2]-x]=True
        try:
            path=folder/'context'
            path.mkdir()
            note['context']=s.vision(gray,path,CONTEXT)[:160]
            if not agrees(note['context']):continue
            alts=[]
            place={frames.get(i,{}).get('place') for i in ids}
            cue=' Indoor light.' if place=={'indoor'} else ''
            for k,(prompt,side) in enumerate(((LOCAL,896),(CHECK,1024))):
                if stop():break
                sub=folder/str(k)
                sub.mkdir()
                raw,alignment=reg.align(gray,flux(gray,sub,prompt+cue,side,seed))
                note['renders'].append(dict(side=side,alignment=alignment,prompt=prompt+cue))
                if alignment['selected']<.70:break
                alt=merge(gray,raw,False)
                Image.fromarray(alt).save(sub/'alt.png')
                if (unusual(lab(base))&warm(lab(alt))&~local).sum()<max(500,.006*gray.size):break
                alts.append(alt)
            if len(alts)!=2:continue
            if net is None:net=s.session('skin',True)
            revised=patches(gray,base,alts,local,net,folder,note)
            Image.fromarray(np.any(revised!=base,axis=2)).save(folder/'patch.png')
            base[:]=revised
        except Exception as exc:
            note['error']=str(exc)
    if net is not None:del net
    reader_checks(g,result,mask,state,tmp,flux,merge,seed,stop,notes)
    return result
