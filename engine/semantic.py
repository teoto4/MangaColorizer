from pathlib import Path
import subprocess,re
from PIL import Image
import numpy as np
import cv2,onnxruntime as ort
ROOT=Path(__file__).resolve().parents[1]
MODELS=ROOT/'models'
SCENE="""Analyze this monochrome comic page for a colorist. Treat lettering only as dialogue. Describe observable actions and interactions in English, not dialogue, no names or invented story. Identify returning figures by visible features. Infer only light and setting supported by the artwork. Use exactly four lines:
Action: (one sentence)
Cast: (brief visible cues)
Setting: indoor or outdoor or mixed or unclear
Light: daylight or night or sunset or artificial or unclear"""
def vision(g,tmp,prompt=SCENE):
    im=Image.fromarray(g)
    im.thumbnail((1400,1400))
    im.save(tmp/'overview.png')
    cmd=[str(ROOT/'engine/vision/llama-mtmd-cli.exe'),'--offline','-m',str(MODELS/'Qwen3-VL-4B-Instruct-Q5_K_M.gguf'),
         '--mmproj',str(MODELS/'mmproj-F16.gguf'),'--image',str(tmp/'overview.png'),'-p',prompt,
         '-n','220','-c','4096','-ngl','99','--temp','0']
    with (tmp/'vision.log').open('wb') as log:
        val=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=log,check=True,timeout=240).stdout.decode('utf8').strip()
    (tmp/'scene.txt').write_text(val,encoding='utf8')
    return val

def direction(scene):
    # Pass a small closed vocabulary, never raw prose or quoted dialogue.
    def field(key,options):
        m=re.search(r'^\s*'+key+r':\s*('+'|'.join(options)+r')\b',scene,re.I|re.M)
        return m[1].lower() if m else ''
    light=field('Light',['daylight','night','sunset','artificial'])
    place=field('Setting',['indoor','outdoor','indoors','outdoors']).rstrip('s')
    return ' '.join(x for x in [place,{'daylight':'natural daylight, cool soft shadows','night':'moonlight, blue shadows','sunset':'golden evening light','artificial':'soft ambient artificial light'}.get(light,''),'consistent lighting for the same scene.'] if x) if light or place else ''

def session(name,gpu=False):
    opt=ort.SessionOptions()
    opt.log_severity_level=3
    opt.enable_mem_pattern=False
    opt.intra_op_num_threads=4
    providers=['CPUExecutionProvider']
    if gpu: providers.insert(0,'DmlExecutionProvider')
    return ort.InferenceSession(str(MODELS/(name+'.onnx')),opt,providers=providers)

def detect(g,side=1024,classes=(0,1)):
    h,w=g.shape
    scale=side/max(h,w)
    a=cv2.resize(g,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    y,x=[(side-v)//2 for v in a.shape]
    canvas=np.full((side,side),114,np.uint8)
    canvas[y:y+a.shape[0],x:x+a.shape[1]]=a
    data=session('manga').run(None,{'images':np.tile(canvas.astype('f')/255,(1,3,1,1))})[0][0].T
    groups=[]
    for c in classes:
        cand=data[data[:,4+c]>.32]
        xy=cand[:,:4].copy()
        xy[:,:2]-=xy[:,2:]/2
        keep=cv2.dnn.NMSBoxes(xy.tolist(),cand[:,4+c].tolist(),.32,.48)
        rects=[]
        for i in keep:
            l,t,u,v=xy[i]
            l,t,r,b=np.round((np.array([l,t,l+u,t+v])-[x,y,x,y])/scale).astype(int).tolist()
            rects.append([max(l,0),max(t,0),min(r,w),min(b,h)])
        groups.append(rects)
    return groups

def crop(g,rect):
    l,t,r,b=rect
    return g[t:b,l:r]

def identity_features(images):
    encoder=session('identity')
    features=[]
    for image in images:
        a=np.array(Image.fromarray(image).resize((384,384),Image.Resampling.BILINEAR))[:,:,None]/255
        data=((a-[.48145466,.4578275,.40821073])/[.26862954,.26130258,.27577711]).astype('f')
        features.append(encoder.run(None,{'input':data.transpose(2,0,1)[None]})[0][0])
    return np.stack(features)

def distance(images):
    if len(images)<2:return np.zeros((len(images),len(images)))
    return session('distance').run(None,{'input':identity_features(images)})[0]
def segment(s,image):
    a=cv2.resize(image,(768,768),interpolation=cv2.INTER_LINEAR).astype('f')/255
    if a.ndim==2:a=a[:,:,None]
    x=((a-[.485,.456,.406])/[.229,.224,.225]).astype('f').transpose(2,0,1)[None]
    m=s.run(None,{'normalized_rgb':x})[0][0]
    return cv2.resize(m.astype('uint8'),image.shape[1::-1],interpolation=cv2.INTER_NEAREST)


def intersection(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))

def area(a):
    return (a[2]-a[0])*(a[3]-a[1])

def rects_for(g,panels):
    bodies,faces=detect(g)
    more,small_heads,frames=detect(g,640,(0,1,2))
    for group,extra in ((bodies,more),(faces,small_heads)):
        for r in extra:
            if all(intersection(r,v)<.45*min(area(v),area(r)) for v in group):group.append(r)
    for r in frames:
        if all(intersection(r,v)<.65*area(r) for v in panels):panels.append(r)
    rects=[r for r in bodies if min(r[2]-r[0],r[3]-r[1])>=32]
    return rects[:16],faces

def panel_for(rect,panels):
    l,t,r,b=rect
    areas=[(max(0,min(r,x2)-max(l,x1))*max(0,min(b,y2)-max(t,y1)),i)
           for i,(x1,y1,x2,y2) in enumerate(panels)]
    area,idx=max(areas,default=(0,-1))
    return idx if area>.48*(r-l)*(b-t) else -1

def cluster(rects,panels,dist,usable):
    where=[panel_for(r,panels) for r in rects]
    sets=[[i] for i in usable if where[i]>=0]
    while True:
        candidates=[]
        for k,a in enumerate(sets):
            for m in range(k):
                b=sets[m]
                if {where[i] for i in a}&{where[i] for i in b}: continue
                ds=[dist[i,j] for i in a for j in b]
                if max(ds)<.111 and min(ds)<.098:
                    candidates.append((max(ds),k,m))
        if not candidates:break
        _,k,m=min(candidates)
        sets[m]+=sets.pop(k)
    return [sorted(a) for a in sets if len(a)>1]

def areas(g,rects,faces,labels,protected):
    ids=np.zeros_like(g)
    parts=np.zeros_like(g)
    overlap=np.zeros_like(g)
    valid=[]
    for i,(box,(a,b)) in enumerate(zip(rects,labels)):
        l,t,r,y=box
        overlap[t:y,l:r]+=1
        confirmed=np.where(a==b,a,0)
        eye=np.isin(a,[4,5])&np.isin(b,[4,5])
        confirmed[eye]=4
        # Reject the cat, headgear and crowds when no face is supported.
        inside=[f for f in faces if l<=(f[0]+f[2])/2<=r and t<=(f[1]+f[3])/2<=y]
        count=np.count_nonzero(confirmed==2)
        if count<max(90,.009*confirmed.size) or len(inside)>1:continue
        if not inside and (count<.036*confirmed.size or eye.sum()<30):continue
        if np.count_nonzero(confirmed==3)<.008*confirmed.size:continue
        valid.append(i)
        ids[t:y,l:r]=i+1
        parts[t:y,l:r]=confirmed
    parts[protected|(overlap>1)|(g<48)]=0
    ids[parts==0]=0
    return ids,parts,valid

def samples(ab,g,ids,parts,group,kind):
    stats={}
    for i in group:
        m=(ids==i+1)&(parts==kind)
        if kind==4:m&=g<218
        if m.sum()<(32 if kind==4 else 220):continue
        colors=ab[m]
        if kind==4:
            sat=np.linalg.norm(colors,axis=1)
            colors=colors[sat>=np.percentile(sat,55)]
        stats[i]=(np.median(colors,axis=0),int(m.sum()))
    return stats

def score(a,g,ids,parts,groups):
    # Compare in the same regions, so a candidate cannot win by hiding a face.
    ab=cv2.cvtColor(a,cv2.COLOR_RGB2LAB)[:,:,1:].astype('f')-128
    spread=[]
    for group in groups:
        for kind in (3,10):
            colors=[v for v,n in samples(ab,g,ids,parts,group,kind).values()]
            if len(colors)>1:
                spread.append(float(np.mean(np.linalg.norm(colors-np.median(colors,axis=0),axis=1))))
    skin=ab[(parts==1)|(parts==2)]
    casts=float(np.mean((skin[:,0]<-4)|(skin[:,1]<-4))) if len(skin) else 0
    error=float(cv2.absdiff(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),g).mean())
    chroma=float(np.linalg.norm(ab,axis=2).mean())
    return dict(spread=float(np.mean(spread)) if spread else None,skin_cast=casts,luma=error,chroma=chroma)

def refine(a,g,ids,parts,groups,protected,guide=None):
    lab=cv2.cvtColor(a,cv2.COLOR_RGB2LAB).astype('f')
    ab=lab[:,:,1:]-128
    alt=cv2.cvtColor(guide,cv2.COLOR_RGB2LAB)[:,:,1:].astype('f')-128 if guide is not None else None
    chroma=np.linalg.norm(ab,axis=2)
    delta=np.zeros_like(ab)
    palette=[]
    for group in groups:
        for kind in (3,4,10):
            stats=samples(ab,g,ids,parts,group,kind)
            if len(stats)<2:continue
            # A large colored region carries more evidence than a tiny profile.
            anchor=max(stats,key=lambda i:np.sqrt(stats[i][1])*min(30,np.linalg.norm(stats[i][0])+3))
            target=stats[anchor][0]
            if np.linalg.norm(target)<6:continue
            if alt is not None and kind!=4:
                hint=samples(alt,g,ids,parts,group,kind)[anchor][0]
                if np.linalg.norm(hint-target)<16:target=.5*(target+hint)
            palette.append(dict(members=list(stats),part=kind,anchor=anchor,ab=target.tolist()))
            for i,(v,n) in stats.items():
                m=(ids==i+1)&(parts==kind)
                if i==anchor and np.array_equal(target,v):continue
                if kind==4:
                    # Iris pixels only. Keep the whites and reflections neutral.
                    m&=(g<222)&(chroma>5)
                shift=target-v
                shift*=min(.85,(23 if kind!=4 else 19)/max(1,np.linalg.norm(shift)))
                delta[m]=shift
    # Correct implausible cold spills, leaving normal warm skin and blush alone.
    for i in np.unique(ids[parts==2]):
        face=ab[(ids==i)&(parts==2)]
        if len(face)<100: continue
        mid=np.median(face,axis=0)
        if min(mid)<-2 or max(mid)>33: continue
        m=(ids==i)&np.isin(parts,[1,2])&((ab[:,:,0]<-5)|(ab[:,:,1]<-6))
        delta[m]=np.clip(mid-ab[m],-19,19)*.75
    active=np.any(delta!=0,axis=2)
    feather=np.minimum(1,cv2.distanceTransform(active.astype('uint8'),cv2.DIST_L2,3)/2)
    lab[:,:,1:]+=delta*feather[:,:,None]
    proposal=cv2.cvtColor(lab.round().clip(0,255).astype('uint8'),cv2.COLOR_LAB2RGB)
    # Bound perceived brightness changes from gamut clipping.
    diff=cv2.absdiff(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),cv2.cvtColor(proposal,cv2.COLOR_RGB2GRAY))
    active&=(diff<=8)&~protected
    result=a.copy()
    result[active]=proposal[active]
    return result,palette

def choose(a,other,g,ids,parts,groups,mask):
    base=score(a,g,ids,parts,groups)
    context=score(other,g,ids,parts,groups) if other is not None else None
    local,palette=refine(a,g,ids,parts,groups,mask)
    local_score=score(local,g,ids,parts,groups)
    result=local
    selected='local'
    if context and base['spread'] is not None and context['spread']<.90*base['spread'] and context['skin_cast']<=base['skin_cast']+.01 and context['chroma']>=.90*base['chroma']:
        # A second interpretation may guide the palette but may not replace the artwork.
        second,pal2=refine(a,g,ids,parts,groups,mask,guide=other)
        second_score=score(second,g,ids,parts,groups)
        if second_score['spread']<local_score['spread'] and second_score['skin_cast']<=local_score['skin_cast']+.005:
            result,palette,selected=second,pal2,'lighting'
    metrics=score(result,g,ids,parts,groups)
    if (base['spread'] is not None and metrics['spread']>base['spread']) or metrics['skin_cast']>base['skin_cast']+.01:
        result,metrics,selected=a,base,'original'
    if np.any(result[mask]!=g[mask,None]):raise ValueError('Protection failed after color transfer')
    return result,dict(base=base,lighting=context,local=local_score,final=metrics,selected=selected,palette=palette,
        changed=int(np.count_nonzero(np.any(result!=a,axis=2))))

def process(g,a,boxes,mask,tmp,flux,side,seed,story):
    panels=list(boxes[0])
    rects,faces=rects_for(g,panels)
    meta=dict(rects=rects,faces=faces,panels=panels)
    if not rects:return a,dict(**meta,groups=[],changed=0,selected='original')
    print('Проверяю лица, волосы, одежду и повторяющиеся фигуры...',flush=True)
    dist=distance([crop(g,r) for r in rects])
    net=session('skin',True)
    labels=[]
    for i,rect in enumerate(rects):
        pair=[segment(net,crop(data,rect)) for data in (g,a)]
        labels.append(pair)
        for k,m in enumerate(pair): Image.fromarray(m).save(tmp/f'parts{i}_{k}.png')
    meta.update(providers=net.get_providers(),distances=dist.tolist())
    del net
    ids,parts,valid=areas(g,rects,faces,labels,mask)
    groups=cluster(rects,panels,dist,valid)
    Image.fromarray(ids).save(tmp/'owners.png')
    Image.fromarray(parts).save(tmp/'parts.png')
    meta.update(groups=groups,usable=valid)
    other=None
    if groups and story:
        print('Анализирую сцену и проверяю второй вариант освещения...',flush=True)
        loc=tmp/'lighting'
        loc.mkdir()
        try:
            scene=vision(g,loc)
            tone=direction(scene)
            meta.update(scene=scene,direction=tone)
            if tone:
                from paint import finish
                other=finish(g,flux(g,loc,tone,side,seed),boxes)[0]
                Image.fromarray(other).save(loc/'candidate.png')
        except (OSError,subprocess.SubprocessError,ValueError) as error:
            meta['lighting_error']=str(error)
    result,details=choose(a,other,g,ids,parts,groups,mask)
    meta.update(details)
    Image.fromarray(a).save(tmp/'baseline.png')
    return result,meta
