"""Read-only material observations on two scales. No creative or clothing priors."""
import numpy as np
from . import wardrobe as w

SCHEMA='moss-material-comparison-1'
LAYER_KEYS=('d42_5','d42_8','d42_11','d42_12')
ARCHIVE_KEYS=('whole','detail')
POLICY=dict(views=list(ARCHIVE_KEYS),fraction=.63,detail_weight=.5,penalty=.26,
            balance=.65,grid=128,overlap='partition-v1')


def reviewed(items,corrections):
    """Apply a reversible audit to training labels only. Records and other splits stay intact."""
    points,groups=w.flatten(items)
    index={r['id']:n for n,r in enumerate(items)}
    w.check(len(index)==len(items) and set(corrections)<=set(index))
    mask=groups=='train'
    w.check(len({i['source']['sha256'] for i in items})==len(index))
    amended=[]
    for name,edits in corrections.items():
        pg=index[name]
        w.check(items[pg]['group']=='train' and isinstance(edits,dict))
        where=np.flatnonzero(points[:,0]==pg)
        for key,reason in edits.items():
            w.check(isinstance(key,str) and key.isdecimal() and str(int(key))==key and int(key)<len(where))
            ix=where[int(key)]
            w.check(isinstance(reason,str) and len(reason.split())>=2)
            label=reason.split()[0]
            prev=w.LABELS[points[ix,3]]
            if label=='drop':
                mask[ix]=False
            else:
                w.check(label in w.LABELS and prev!=label)
                points[ix,3]=w.LABELS.index(label)
            amended.append(dict(id=name,mark=int(key),index=int(ix),source=items[pg]['source']['sha256'],
                                old=prev,new=label,reason=reason.split(None,1)[1]))
    return points,groups,mask,amended


def fit(points,mask,features):
    """Fixed recipe. No model selection, calibration or quality measurements on the test data."""
    w.check(points.shape==(len(mask),4) and mask.dtype==np.bool_ and 4<=mask.sum()<=4096)
    y=points[mask,3]
    counts=np.bincount(y,minlength=4)
    w.check(len(counts)==4 and np.all(counts>0))
    k=np.zeros((len(y),len(y)),dtype='f')
    train={}
    for layer in LAYER_KEYS:
        a,b=[features[name+'_'+layer][mask].astype('f') for name in ARCHIVE_KEYS]
        w.check(a.shape==b.shape==(len(y),768) and np.isfinite(a).all() and np.isfinite(b).all())
        w.check(all(np.max(abs(np.linalg.norm(t,axis=1)-1))<.01 for t in (a,b)))
        train[layer]=(a+b)*.5
        k+=train[layer]@train[layer].T/len(LAYER_KEYS)
    k.flat[::len(y)+1]+=POLICY['penalty']*(counts[y]/counts.mean())**POLICY['balance']
    dual=np.linalg.solve(k,np.eye(4,dtype='f')[y]-.25)
    return {layer:t.T@dual/len(LAYER_KEYS) for layer,t in train.items()}


def grid_size(size):
    return tuple(max(8,round(n*POLICY['grid']/max(size))) for n in size)


def weight_xy(x,y,size,rect):
    """Give each overlapping neighbour a smooth complementary weight, also at the corners."""
    def ramp(v,a,b,extent):
        if a==0 and b==extent:
            return np.ones_like(v)
        overlap=2*(b-a)-extent
        w.check(overlap>0 and (a==0 or b==extent))
        t=np.clip(((v-a) if a else (b-v))/overlap,0.,1.)
        return t*t*(3-2*t)
    l,t,r,b=rect
    return ramp(x,l,r,size[0])*ramp(y,t,b,size[1])


def sample(field,xy,size):
    """Bilinear lookup at source pixel centres with edge extension."""
    w.check(field.ndim==3 and xy.ndim==2 and xy.shape[1]==2 and np.isfinite(field).all())
    wh=np.array(field.shape[1::-1])
    w.check(len(size)==2 and np.all(xy>=0) and np.all(xy<np.asarray(size)))
    pos=np.clip((xy+.5)*wh/size-.5,0,wh-1)
    left=pos.astype('i')
    right=np.minimum(left+1,wh-1)
    dx,dy=(pos-left).T
    dx=dx[:,None]
    dy=dy[:,None]
    x,y=left.T
    r,b=right.T
    return ((1-dy)*((1-dx)*field[y,x]+dx*field[y,r])+dy*((1-dx)*field[b,x]+dx*field[b,r])).astype('f')


def trials(ys,baseline,student):
    w.check(len(ys)>0)
    old=baseline.argmax(1)
    new=student.argmax(1)
    def kinds(a):
        return ((a==1)&(ys==3))|((a==3)&(ys==1))
    return dict(baseline=w.quality(ys,baseline),candidate=w.quality(ys,student),
                fixed=int(np.sum((old!=ys)&(new==ys))),lost=int(np.sum((old==ys)&(new!=ys))),
                resolved_swaps=int(np.sum(kinds(old)&(new==ys))),
                new_swaps=int(np.sum((old==ys)&kinds(new))))
