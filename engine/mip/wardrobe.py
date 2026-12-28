"""Material evidence from a drawing. Scores are not a licence to change the drawing."""
import numpy as np

CLASSES=(0,1,3,10)  # other, exposed skin, hair, textile
LABELS=('other','skin','hair','cloth')
SCHEMA='moss-wardrobe-1'


def check(ok):
    if not ok:
        raise ValueError('Incompatible wardrobe evidence')


def flatten(items):
    result=[]
    for i,row in enumerate(items):
        for x,y,label,unused in row['marks']:
            check(label in CLASSES and row['group'] in ('train','val','test','transfer'))
            result.append((i,x,y,CLASSES.index(label),row['group']))
    check(len(result)>0)
    return (np.asarray([x[:4] for x in result],dtype=np.int32),
            np.asarray([x[4] for x in result]))


def quality(labels,scores):
    check(scores.shape==(len(labels),4) and len(labels)>0 and np.isfinite(scores).all())
    pred=np.argmax(scores,axis=1)
    cm=np.bincount(labels*4+pred,minlength=16).reshape(4,4)
    recall=np.diag(cm)/np.maximum(1,cm.sum(1))
    precision=np.diag(cm)/np.maximum(1,cm.sum(0))
    f1=2*recall*precision/np.maximum(1e-8,recall+precision)
    return dict(n=len(labels),matrix=cm.tolist(),correct=int(np.trace(cm)),
                accuracy=round(float(np.trace(cm)/len(labels)),5),
                macro=round(float(np.mean(f1)),5),
                skin_cloth=round(float(np.mean(f1[[1,3]])),5),
                recall=dict(zip(LABELS,np.round(recall,4).tolist())),
                precision=dict(zip(LABELS,np.round(precision,4).tolist())),
                swaps=int(cm[1,3]+cm[3,1]))


def normalize(data):
    return data/np.linalg.norm(data,axis=-1,keepdims=True).clip(min=1e-6)


def combinations(keys):
    """Fixed families. Compare encoders on the same held-out annotations before testing."""
    keys=sorted(keys)
    def mix(*parts):
        out={}
        for prefix,total in parts:
            group=[name for name in keys if name.startswith(prefix)]
            check(len(group)>0)
            out.update({k:total/len(group) for k in group})
        check(abs(sum(out.values())-1)<1e-6)
        return out
    options={}
    if any(k.startswith('d') for k in keys):
        options['dino']=mix(('d',1.))
        options['dino42']=mix(('d42_',1.))
        options['dino70']=mix(('d70_',1.))
    if any(k.startswith('m') for k in keys):
        options['moss']=mix(('m',1.))
        options['moss_mid']=mix((('m10','m16','m22','m28'),1.))
        options['moss_deep']=mix((('m22','m28','m34','m40'),1.))
        if 'dino' in options:
            options['mixed']=mix(('d',.5),('m',.5))
            options['mixed_mid']=mix(('d',.5),(('m10','m16','m22','m28'),.5))
    return options


def confidence(scores):
    ranked=np.sort(scores,axis=-1)
    return ranked[...,-1]-ranked[...,-2]


def probabilities(scores,temperature=.14):
    """A normalized vote for rendering. Not an empirical posterior."""
    check(temperature>0 and scores.shape[-1]==4 and np.isfinite(scores).all())
    a=np.exp((scores-scores.max(axis=-1,keepdims=True))/temperature)
    return a/a.sum(axis=-1,keepdims=True).clip(min=1e-8)


def fit(points,groups,features,penalty=.26):
    """A class-balanced kernel ridge fit on training points only. Choose on validation."""
    tr=groups=='train'
    va=groups=='val'
    check(np.count_nonzero(tr)>3 and np.count_nonzero(va)>0 and penalty>0)
    labels=points[:,3]
    counts=np.bincount(labels[tr],minlength=4)
    check(np.all(counts>0))
    n=int(counts.sum())
    check(n<=4096)
    weight=(counts[labels[tr]]/np.mean(counts))**.65
    target=np.eye(4,dtype=np.float32)[labels[tr]]-.25
    kernels={}
    for name,value in features.items():
        check(value.ndim==2 and value.shape[0]==len(groups) and np.isfinite(value).all())
        support=value[tr].T
        kernels[name]=(value[tr]@support,value[va]@support)
    runs={}
    for name,coefs in combinations(features).items():
        train=sum(w*kernels[k][0] for k,w in coefs.items())
        val=sum(w*kernels[k][1] for k,w in coefs.items())
        train.flat[::n+1]+=penalty*weight
        dual=np.linalg.solve(train,target)
        report=quality(labels[va],val@dual)
        score=.6*report['skin_cloth']+.4*report['macro']
        runs[name]=dict(weights=coefs,report=report,score=round(score,6),dual=dual)
    selected=max(runs,key=lambda name:(runs[name]['score'],-len(runs[name]['weights'])))
    dual=runs[selected]['dual']
    head={key:(features[key][tr].T@dual)*weight for key,weight in runs[selected]['weights'].items()}
    report={k:{field:t for field,t in v.items() if field!='dual'} for k,v in runs.items()}
    return head,dict(schema=SCHEMA,classes=LABELS,training=counts.tolist(),penalty=penalty,
                     chosen=selected,comparisons=report)


def predict(features,head):
    check(len(head)>0 and all(k in features for k in head))
    result=sum(features[k]@v for k,v in head.items())
    check(result.shape[-1]==4 and np.isfinite(result).all())
    return result
