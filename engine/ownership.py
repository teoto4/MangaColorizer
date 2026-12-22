"""Associate a linked face with visible material in the original panel."""
import cv2
import numpy as np
import semantic as s
import object_mask as om
import pose


def intersection(a,b):
    return [max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])]


def contains(box,point):
    return box[0]<=point[0]<box[2] and box[1]<=point[1]<box[3]


def attached(candidate,seeds,bridge):
    """Keep connected original material with enough overlap with the anchor."""
    data=candidate.astype('uint8')
    if bridge>1:
        data=cv2.morphologyEx(data,cv2.MORPH_CLOSE,np.ones((bridge,bridge),np.uint8))
    count,labels=cv2.connectedComponents(data,connectivity=8)
    hits=np.bincount(labels[seeds&candidate],minlength=count)
    keep=hits>=max(8,int(seeds.sum()*.012))
    keep[0]=False
    return candidate&keep[labels]


def instance_mask(g,frame,face,foreign,detected,net,encoded,material):
    """Propose a person mask using face prompts and an optional verified pose."""
    l,t,r,b=frame
    ox=np.array([l,t])
    x,y,u,v=face
    center=np.array([(x+u)*.5,(y+v)*.5])
    w,h=u-x,v-y
    other=[np.array([(a+c)*.5,(d+e)*.5]) for a,d,c,e in foreign
           if contains(frame,((a+c)*.5,(d+e)*.5))]
    points=[]
    arm=None
    repeated_arm=None
    try:
        joints=pose.skeleton(g,detected)
        heads=[p for p in joints[:5] if p[2]>=.40 and contains(face,p)]
        if heads and min(joints[5,2],joints[6,2])>=.45:
            shoulders=(joints[5,:2]+joints[6,:2])/2
            width=np.linalg.norm(joints[5,:2]-joints[6,:2])
            if .32*w<width<3*w and .55*h<np.linalg.norm(shoulders-center)<3.8*h:
                chest=shoulders+.25*(shoulders-center)
                if contains(detected,chest) and contains(frame,chest):points.append(chest)
        if not points:
            views=[]
            for angle in (-30,-40,30,40):
                j=pose.rotated(g,detected,angle)
                if sum(p[2]>=.40 and contains(face,p) for p in j[:5])<2:continue
                for shoulder,elbow in ((5,7),(6,8)):
                    p,q=j[shoulder],j[elbow]
                    if min(p[2],q[2])<.48 or np.linalg.norm(p[:2]-center)>2.1*w:continue
                    if not .45*w<np.linalg.norm(p[:2]-q[:2])<3*w:continue
                    seed=(p[:2]+q[:2])/2
                    if not contains(frame,seed):continue
                    px,py=np.rint(seed).astype(int)
                    if not contains(frame,(px,py)) or not material[py-t,px-l]:continue
                    line=np.array([p[:2]-ox,q[:2]-ox])
                    for peer in views:
                        if np.linalg.norm(peer-line,axis=1).max()<.22*w:
                            repeated_arm=(peer+line)/2
                            break
                    views.append(line)
                    if repeated_arm is not None:break
                if repeated_arm is not None:
                    arm=repeated_arm
                    points.append(arm.mean(0)+ox)
                    break
    except Exception as error:
        print('Pose unavailable for association',error,flush=True)
    gray=s.crop(g,frame)
    def arm_mask(line):
        tube=np.zeros_like(gray,'uint8')
        cv2.line(tube,tuple(line[0].astype(int)),tuple(line[1].astype(int)),1,max(11,int(w*.47)))
        return tube>0
    if tuple(frame) not in encoded:
        # A page may have several distinct crops. Keep only the current encoder output.
        encoded.clear()
        encoded[tuple(frame)]=om.encode(om.init('encoder',True),gray)
    feed=encoded[tuple(frame)]
    best=None
    for head in (center,center+[0,-.16*h],center+[.12*w,.10*h]):
        prompt=[head,*points,*other]
        flags=[1]*(1+len(points))+[0]*len(other)
        if len(prompt)==1:prompt.append(np.zeros(2)+ox);flags.append(-1)
        masks,scores=om.decode(net,feed,[[p-ox for p in prompt]],[flags],gray.shape)
        candidates=[]
        box=intersection(frame,detected)
        dx,dy,du,dv=np.asarray(box)-np.tile(ox,2)
        for raw,score in zip(masks.reshape(-1,256,256),scores.ravel()):
            if not np.isfinite(score) or score<(.62 if arm is not None else .72):continue
            use=cv2.resize(raw,gray.shape[::-1],interpolation=cv2.INTER_LINEAR)>0
            n=use.sum()
            inside=use[dy:dv,dx:du].sum()
            if n<1.10*w*h or inside<.68*n:continue
            if any(use[int(p[1]-t),int(p[0]-l)] for p in other):continue
            if not use[int(center[1]-t),int(center[0]-l)]:continue
            if points and not all(use[int(p[1]-t),int(p[0]-l)] for p in points):continue
            core=use[max(0,y-t):v-t,max(0,x-l):u-l]
            if core.mean()<.55:continue
            candidates.append((float(score),use))
        if candidates:
            score,use=max(candidates,key=lambda p:p[0])
            if best is None:best=use
            else:
                common=best&use
                if common.sum()<.72*min(best.sum(),use.sum()):break
                if arm is not None:
                    # A single arm can corroborate an instance locally, but
                    # cannot establish who owns the rest of the torso.
                    common&=arm_mask(arm)
                result=np.zeros_like(g,bool)
                s.crop(result,frame)[:]=common
                return result
    if repeated_arm is None:return None
    tube=arm_mask(repeated_arm)
    # Two stable poses and two material parses support only the central
    # strip of the arm. With another head in the crop, require the SAM mask too.
    if other or np.count_nonzero(tube&material)<.65*tube.sum():return None
    result=np.zeros_like(g,bool)
    s.crop(result,frame)[:]=tube&material
    return result


def infer(g,a,page,state,net):
    """Return one ownership mask per linked appearance. Unclear pixels belong to nobody."""
    output=[]
    encoded={}
    cast=page['cast']
    all_faces=[*state.get('detected_faces',[]),*[f['face'] for f in cast]]
    for item in cast:
        face=item['face']
        x,y,u,v=face
        w,h=u-x,v-y
        box=item['rect']
        possible=[r for r in state['rects'] if s.intersection(r,face)>.80*s.area(face)]
        panel=item['panel']
        panels=state.get('ownership_panels',[])
        frame=panels[panel] if 0<=panel<len(panels) and s.intersection(panels[panel],face)>.84*s.area(face) else [
            0,0,g.shape[1],g.shape[0]]
        foreign=[f for f in all_faces if s.intersection(f,face)<.35*min(s.area(f),s.area(face))]
        # Extend hair beyond the tight head crop where line art and colour
        # agree and the same connected strand reaches the head.
        detected=max(possible,key=s.area,default=box)
        wide=[max(0,min(detected[0],x-w)),max(0,min(detected[1],y-h)),
              min(g.shape[1],max(detected[2],u+w)),min(g.shape[0],max(detected[3],v+h))]
        wide=intersection(wide,frame)
        original=s.segment(net,s.crop(g,wide))
        colored=s.segment(net,s.crop(a,wide))
        agreed=original==colored
        l,t,r,b=wide
        yy,xx=np.ogrid[t:b,l:r]
        head=((xx-(x+u)/2)/w)**2+((yy-(y+v)/2)/h)**2
        competing=np.zeros_like(agreed)
        for cx,cy,cu,cv in foreign:
            if not s.intersection(wide,[cx,cy,cu,cv]):continue
            near=((xx-(cx+cu)/2)/(cu-cx))**2+((yy-(cy+cv)/2)/(cv-cy))**2
            competing|=near<head
        bridge=max(3,min(11,int(w*.05)))|1
        hair=attached(agreed&(original==3)&~competing,head<.72,bridge)
        body=None
        if possible and s.area(wide)>1.7*s.area(face):
            crop=intersection(detected,frame)
            local=[crop[0]-l,crop[1]-t,crop[2]-l,crop[3]-t]
            material=s.crop(agreed&np.isin(original,(1,10)),local)
            try:body=instance_mask(g,crop,face,foreign,detected,om.init('decoder',False),encoded,material)
            except (OSError,ValueError,RuntimeError,cv2.error,
                    om.rt.capi.onnxruntime_pybind11_state.NoSuchFile,
                    om.rt.capi.onnxruntime_pybind11_state.RuntimeException) as error:
                print('Instance mask unavailable',error,flush=True)
        if body is not None:
            safe=s.crop(body,wide)&agreed&~competing
            skin=safe&(original==1)
            textile=safe&(original==10)
        else:
            skin=textile=np.zeros_like(agreed)
        output.append(dict(rect=wide,hair=hair,skin=skin,textile=textile))
    # A pixel claimed by different identities is unsafe regardless of class.
    for i,one in enumerate(output):
        r=one['rect']
        for k,two in enumerate(output):
            if i>=k or cast[i]['card']['key']==cast[k]['card']['key']:continue
            t=two['rect']
            if not s.intersection(r,t):continue
            l,y,u,v=intersection(r,t)
            a0=np.s_[y-r[1]:v-r[1],l-r[0]:u-r[0]]
            b0=np.s_[y-t[1]:v-t[1],l-t[0]:u-t[0]]
            fields=('hair','skin','textile')
            conflict=np.logical_or.reduce([one[key][a0] for key in fields])
            conflict&=np.logical_or.reduce([two[key][b0] for key in fields])
            for key in fields:
                one[key][a0]&=~conflict
                two[key][b0]&=~conflict
    return output
