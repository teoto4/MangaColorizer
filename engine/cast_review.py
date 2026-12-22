"""Candidate roster from page context. Uncertain detections stay visible for review."""
import cv2
import numpy as np
import semantic as s


def dark_borders(g):
    """Estimate possible flashback boundaries from dark outer gutters."""
    h,w=g.shape
    sample=max(3,w//65)
    left=(g[:,:sample]<38).mean(axis=1)
    right=(g[:,-sample:]<38).mean(axis=1)
    a=np.maximum(left,right)
    scores=[float(np.mean(z>.76)) for z in np.array_split(a,10)]
    return [int(round(x*100)) for x in scores]

def band(g):
    scores=np.float32(dark_borders(g))/100
    return ''.join('B' if x>.72 else '-' if x<.3 else '?' for x in scores)

def measure(g,f,net):
    x,y,u,v=f['face']
    l,t,r,b=f['view']
    labels=s.segment(net,g[t:b,l:r])
    center=labels[y-t:v-t,x-l:u-l]
    return [int(100*q.mean()) for q in (center==2,(center>3)&(center<10),labels==3,center==1)]


def evidence(g,f,scores):
    x,y,u,v=f['face']
    h=v-y
    top=g[max(0,y-h//2):y+h//4,max(0,x-h//5):u+h//5]
    ink=(top<45).astype('uint8')
    solid=cv2.distanceTransform(np.pad(ink,1),cv2.DIST_L2,3).max()/h
    face,detail,hair,skin=scores
    return dict(valid=bool(face>=15 and detail>=2 and hair>=5 and skin<35),
                solid=bool(solid>.14 and ink.mean()>.28),hair=hair,ink=int(100*ink.mean()))


def enrich(data,read,progress,measurements=None):
    net=None
    for i,page in enumerate(data['pages']):
        progress(f"Проверяю лица и границы сцен · {i+1} из {len(data['pages'])}")
        g=read(i)
        page['borders']=band(g)
        for k,f in enumerate(data['faces']):
            if f['page']!=i or f['tag'][0]=='none':continue
            if measurements is None:
                if net is None:net=s.session('skin',True)
                scores=measure(g,f,net)
            else:scores=measurements[k]
            f['features']=evidence(g,f,scores)
    data['roster_version']=1


def roster(data):
    """Propose identities, not forced colour labels. Require direct visual support."""
    faces=data['faces']
    dist=np.array(data['distances'])
    def strong(i):return faces[i].get('features',{}).get('valid',False)
    live=[i for i in range(len(faces)) if strong(i)]
    if not live:return []
    owners={i:i for i in live}
    groups={i:[i] for i in live}
    def allowed(i,j):
        a,b=faces[i],faces[j]
        if a['page']==b['page'] and a['panel']==b['panel']>=0:return False
        if {a['tag'][0],b['tag'][0]}=={'woman','man'}:return False
        x,y=a['features'],b['features']
        if x['solid']!=y['solid'] and max(x['hair'],y['hair'])<25:return False
        if min(x['hair'],y['hair'])<19 and max(x['hair'],y['hair'])>39 and dist[i,j]>.06:return False
        return True
    pairs=[]
    for i in live:
        for j in live:
            if j<=i:continue
            a,b=faces[i],faces[j]
            gap=abs(a['page']-b['page'])
            bonus=.005 if 0<gap<=2 else 0
            pairs.append((dist[i,j]-bonus,i,j))
    # Revisit early edge rejections once more views have joined a group.
    ordered=sorted(p for p in pairs if p[0]<=.079)
    for score,i,j in ordered*2:
        u,v=owners[i],owners[j]
        if u==v:continue
        one,two=groups[u],groups[v]
        if any(not allowed(k,t) for k in one for t in two):continue
        cross=dist[np.ix_(one,two)]
        supported=((cross<.093).sum()>=4 and np.min(cross)<.07 and
                   min(len(one),len(two))>=2)
        # A profile against a full face can be dissimilar. Require either
        # several views in common or a strong direct match plus a second view.
        close=np.min(cross)<.06 and (cross<.10).sum()>=2
        if np.max(cross)>(.23 if supported else .20 if close else .18):continue
        if np.median(cross)>(.125 if supported else .112):continue
        if len(one)>1 and len(two)>1 and (cross<.093).sum()<2:continue
        for t in two:owners[t]=u
        groups[u]+=groups.pop(v)
    # Isolated crops with no eyes or only a fragment are still available
    # in the review tray. Never create a dozen independent people from them.
    chosen=[]
    for group in groups.values():
        f=faces[group[0]]
        if len(group)==1 and len(live)>4 and min(dist[group[0],j] for j in live if j!=group[0])<.105:
            if not f['features']['solid'] and f['features']['hair']>=20:continue
        chosen.append(sorted(group))
    return sorted(chosen,key=lambda z:(-len(z),min(z)))


def transitions(data,scenes):
    pages=data['pages']
    for i,page in enumerate(pages):
        code=page.get('borders','')
        if not code:continue
        start=code.find('BBBB')
        if start<0:continue
        end=code.find('-',start+4)
        if end<0:end=len(code)
        prev=i and pages[i-1].get('borders','').endswith('BB')
        if start>0 or not prev:scenes[i]['reasons'].append('начало вставки?')
        if end<len(code):scenes[i]['reasons'].append('возврат к основной сцене?')
        w,h=page['size']
        scenes[i]['boundary']=[0,int(h*start/len(code)),w,int(h*end/len(code))]
