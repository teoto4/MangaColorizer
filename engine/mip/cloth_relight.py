"""Reconcile a high-key inset with its dark-haired portrait and the book's own colour cover.

Only grayscale measurements participate in the identity decision. Alternative
values exist inside the descriptor extractor only. They are never model input
for rendering, a new reference, a body/wardrobe link or a replacement image.
"""
import cv2
import numpy as np
from .wardrobe import check
from .cloth_colour import linear_lab

VERSION='moss-cover-inset-1'


def descriptors(gray,parses):
    """Three tone-normalised views for a *second*, one-way identity test."""
    check(gray.ndim==2 and gray.dtype==np.uint8 and min(gray.shape)>0 and parses.shape==(4,*gray.shape))
    mask=((parses==3).sum(0)>=2)&((parses==1).sum(0)<2)
    k=min(gray.shape)
    weight=cv2.GaussianBlur(mask.astype('f'),(0,0),max(1.,.004*k))
    line=cv2.GaussianBlur(gray,(0,0),max(1.,k*.0026))
    local=cv2.GaussianBlur(gray,(0,0),max(3.,k*.022))
    ridge=np.maximum(0.,local.astype('f')-line)
    values=[gray.astype('f')*(1-.92*weight)+weight*6,
            247-209*weight-2.8*ridge,
            line*(1-weight)+weight*(253-line)*.14+10*weight]
    return [v.clip(0,255).astype('uint8') for v in values]


def _size(box):
    l,t,r,b=box
    return (r-l)*(b-t)


def _track(row,links):
    return links.get((row['page'],row['figure']),{}).get('track')


def witness(j,subjects,links,track):
    """An existing portrait is necessary even with a very good descriptor match."""
    target=subjects[j]
    h=target['head']
    g=target['source']
    if (h['score']<.77 or not h['figure'] or _track(h,links) is not None
            or g['light']<134 or g['dark']>.23 or g['support']<950):
        return
    l,t,r,b=h['head']
    if min(r-l,b-t)<130:
        return
    options=[]
    for k,item in subjects.items():
        row=item['head']
        if (j==k or h['page']!=row['page'] or row['figure']==h['figure'] or row['score']<.75
                or _track(row,links)!=track or item['source']['light']>58
                or item['source']['support']<650):
            continue
        x,y,u,v=row['head']
        scale=_size(h['head'])/_size(row['head'])
        cross=max(0,min(r,u)-max(l,x))*max(0,min(b,v)-max(t,y))
        affinity=float(item['vector']@target['vector'])
        if scale>1.8 and cross<.05*_size(row['head']) and affinity>.66:
            options.append(dict(anchor=k,texture=round(affinity,5),ratio=round(scale,4)))
    if len(options)==1:
        return options[0]


def neighbours(j,record,rows,links,track,distances,cover):
    """A second independent route for a large inset between two confirmed appearances.

    Never transfer when a different person was identified in the candidate.
    No transitive merge between profiles. The candidate must still match the
    unmodified faces and the cover directly in decide().
    """
    row=rows[j]
    light=record['source']
    if (row['score']<.78 or not row['figure'] or _track(row,links) is not None
            or light['light']<168 or light['dark']>.18 or light['support']<2000 or
            _size(row['head'])<38500 or cover['index']==record['index']):
        return
    similarity=float(cover['vector']@record['vector'])
    if similarity<.70:
        return
    context=[]
    for p in (row['page']-1,row['page']+1):
        hits=sorted((float(distances[1,j,k]),k) for k,r in enumerate(rows)
                    if r['page']==p and _track(r,links)==track and r['score']>=.65)
        if not hits or hits[0][0]>.138:
            return
        context.append(hits[0][1])
    return dict(adjacent=context,texture=round(similarity,5))


def decide(j,anchor,track,rows,links,unmodified,normal,exclude,*,adjacent=None,portrait=None):
    """Require independent page support and reject a near-tie between different cores.

    All unmodified raw views, including the face-only descriptor, retain a veto.
    No vote from the target, its own page, the colour cover or its twin.
    """
    check(0<=j<len(rows) and track>0 and
          unmodified.shape==(4,len(rows)) and normal.shape==(3,len(rows)) and
          np.isfinite(unmodified).all() and np.isfinite(normal).all())
    q=rows[j]
    check(_track(q,links) is None)
    if q['page'] in exclude:
        return
    votes=np.median(normal,axis=0)
    if adjacent is not None:
        check(anchor is None and len(adjacent)==2 and portrait is not None and
              0<=portrait<len(rows) and rows[portrait]['page'] in exclude)
        if (votes[portrait]>.089 or normal[:,portrait].max()>.122 or unmodified[1,portrait]>.16 or
                any(rows[k]['page']!=q['page']+d or _track(rows[k],links)!=track or
                    rows[k]['page'] in exclude or unmodified[1,k]>.138 or votes[k]>.097
                    for d,k in zip((-1,1),adjacent))):
            return
        source=portrait
    else:
        check(anchor is not None and 0<=anchor<len(rows) and j!=anchor)
        other=rows[anchor]
        check(q['page']==other['page'] and _track(other,links)==track)
        if (unmodified[1,anchor]>.134 or unmodified[:,anchor].max()>.17 or
                votes[anchor]>.067 or normal[:,anchor].max()>.095):
            return
        source=anchor
    pool={}
    for k,r in enumerate(rows):
        if r['page'] in exclude or r['page']==q['page'] or r['score']<.55:
            continue
        key=_track(r,links)
        if key is None:
            continue
        places=pool.setdefault(key,{})
        value=float(votes[k])
        if r['page'] not in places or value<places[r['page']][0]:
            places[r['page']]=(value,k)
    def score(pages):
        by_page=sorted(pages.values())
        return float(np.median([d for d,_ in by_page[:3]]))
    winners=pool.get(track,{})
    good=[(int(p),k) for p,(d,k) in winners.items() if d<.073 and normal[:,k].max()<.109]
    if len(good)<(10 if adjacent is not None else 5):
        return
    best=score(winners)
    rivals=[score(group) for key,group in pool.items() if key!=track and len(group)>=2]
    if best>.063 or (rivals and min(rivals)<best+.013):
        return
    if adjacent is not None and (best>.053 or (rivals and min(rivals)<best+.023)):
        return
    # A missing track is not permission to pick whichever cover looks appealing.
    # Require the face-only view to match several of these same pages independently.
    same=[(p,k) for p,k in good if unmodified[1,k]<.114]
    if len(same)<3:
        return
    return dict(pages=[p for p,k in good],heads=[k for p,k in good],face_pages=[p for p,k in same],
                score=round(best,5),alternative=round(min(rivals),5) if rivals else None,
                face=round(float(unmodified[1,source]),5),median=round(float(votes[source]),5))


def structure(gray,rgb,where):
    """Registration on strong printed lines. Small screentone dots do not count as edges."""
    check(gray.ndim==2 and gray.dtype==rgb.dtype==np.uint8 and rgb.shape==(*gray.shape,3)
          and where.shape==gray.shape and where.dtype==bool)
    def edge(z,lo,hi):
        return cv2.Canny(cv2.GaussianBlur(z,(0,0),1.25),lo,hi)
    mask=cv2.dilate(where.astype('uint8'),np.ones((17,17),np.uint8))>0
    traced=(edge(gray,120,240)>0)&mask
    rendered=edge(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),50,100)
    matches=cv2.dilate(rendered,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0
    if traced.sum()<230:
        return 0.
    return round(float(matches[traced].mean()),5)


def strands(subject,owner,grid,raw,screen,coloured):
    """Grow a high-key strand using print structure and two independent crop scales.

    The colour render may refine an edge. It cannot provide the identity, the
    colour to paint, or a connected component not anchored in original hair.
    """
    x,y,r,b=subject['rect']
    l,t,u,a=subject['head']['head']
    h,w=a-t,u-l
    shape=(b-y,r-x)
    check(grid.shape[:2]==owner.shape==subject['core'].shape==shape and
          raw.shape==(4,*shape) and screen.shape==coloured.shape==(2,*shape))
    yy,xx=np.ogrid[y:b,x:r]
    visible=(xx>=l-.09*w)&(xx<=u+.085*w)&(yy>t-.09*h)&(yy<a+.05*h)
    v=(screen==3).sum(0)
    p=(coloured==3).sum(0)
    n=(raw==3).sum(0)
    d=grid[:,:,2]-grid[:,:,[0,1,3]].max(2)
    skin=(screen==1).sum(0)+(coloured==1).sum(0)
    belong=(owner==0)|(owner==subject['head']['figure'])
    main=visible&belong&(v>0)&(p>0)&(d>-.12)&(v+p+n>=3)
    inside=visible&belong&(d>.16)&(skin<2)&(((p>=1)&(v+p+n>=3))|((d>.31)&(p>=2)))
    permitted=visible&belong&(d>.39)&(skin==0)&(p>=1)
    # A coarse patch may straddle a fringe and a face. Require original
    # support plus three out of four scaled views before lifting its veto.
    fine=visible&belong&(v+p>=3)&(n>=1)&(skin==0)
    candidate=(main|inside|permitted|fine)&(skin<3)
    cnt,parts,stats,_=cv2.connectedComponentsWithStats(candidate.astype('uint8'),connectivity=8)
    hits=np.bincount(parts[subject['core']&candidate],minlength=cnt)
    keep=hits>max(75,.0015*subject['core'].sum())
    keep[0]=False
    pure=keep[parts]
    cnt,holes,stats,_=cv2.connectedComponentsWithStats((~pure).astype('uint8'),connectivity=4)
    uncertain=(skin>1)|(d<.09)|(~belong)
    touch=np.bincount(holes[uncertain],minlength=cnt)
    allow=(touch<.04*stats[:,4])&(stats[:,4]<.007*h*w)&(stats[:,4]>0)
    allow[np.unique(np.concatenate([holes[0],holes[-1],holes[:,0],holes[:,-1],[0]]))]=False
    return pure|(allow[holes]&visible&~uncertain)


QUANTILES=(2,5,15,28,45,62,77,90,96)


def cover_curve(rgb,core,tone):
    """A small robust swatch sequence from the matching cover, never the training book."""
    check(rgb.shape==(*core.shape,3) and core.dtype==bool and rgb.dtype==np.uint8)
    if core.sum()<720:
        return
    base=np.array(tone,'f')
    check(base.shape==(2,) and np.isfinite(base).all())
    if not 6.<np.linalg.norm(base)<31.:
        return
    source=linear_lab(rgb[core][None])[0]
    strength=np.linalg.norm(source[:,1:],axis=1)
    source=source[(source[:,0]>13)&(source[:,0]<79)&(strength>6)&(strength<50)]
    if len(source)<max(530,.22*core.sum()):
        return
    levels=np.percentile(source[:,0],QUANTILES)
    if levels[-1]-levels[0]<11:
        return
    bins=[source[np.abs(source[:,0]-l)<6.,1:] for l in levels]
    if min(map(len,bins))<32:
        return
    swatches=np.float32([np.median(points,axis=0) for points in bins])
    energy=np.linalg.norm(swatches,axis=1)
    angle=(swatches@base)/(np.maximum(energy,1.)*np.linalg.norm(base))
    if (energy.min()<4. or energy.max()>38 or np.median(angle)<.86 or angle.min()<.52 or
            np.linalg.norm(np.median(swatches,axis=0)-base)>9.):
        return
    return dict(ab=swatches.round(4).tolist(),light=levels.round(4).tolist(),pixels=len(source))


def colour(rgb,mask,curve):
    """Use cover quantiles as a/b directions. Preserve local contrast and paper."""
    check(rgb.shape==(*mask.shape,3) and mask.dtype==bool and rgb.dtype==np.uint8)
    if mask.sum()<650:
        return rgb.copy(),dict(pixels=0,reason='missing region')
    a=linear_lab(rgb[mask][None])[0]
    active=a[(a[:,0]>10)&(a[:,0]<93)]
    if len(active)<max(560,.35*len(a)):
        return rgb.copy(),dict(pixels=0,reason='ink or white')
    light=np.percentile(active[:,0],QUANTILES)
    ab=np.array(curve['ab'],'f')
    check(ab.shape==(len(QUANTILES),2) and np.isfinite(ab).all() and np.linalg.norm(ab,axis=1).max()<=38.)
    before=np.median(active[:,1:],axis=0)
    if (light[-1]-light[0]<14 or np.diff(light).min()<=0 or
            np.linalg.norm(np.median(ab,axis=0)-before)<9.):
        return rgb.copy(),dict(pixels=0,reason='limited contrast or small drift')
    target=np.stack([np.interp(a[:,0],light,col) for col in ab.T],1)
    target/=np.maximum(1.,np.linalg.norm(target,axis=1,keepdims=True))
    strength=.70*np.minimum(np.linalg.norm(a[:,1:],axis=1),32)
    strength+=.30*np.interp(a[:,0],light,np.linalg.norm(ab,axis=1))
    wanted=target*strength[:,None]
    new=a.copy()
    l=a[:,0]
    fall=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,3)[mask]
    alpha=np.clip((l-6.)/11,0,1)*np.clip(.26+fall/2.5,0,1)
    alpha*=np.clip((100.-l)*.25+np.linalg.norm(a[:,1:],axis=1)*.34,0,1)
    new[:,1:]=a[:,1:]+(wanted-a[:,1:])*alpha[:,None]
    # Saturated blue highlights in particular go out of gamut long before
    # yellow at the same L*. Reduce chroma along the intended hue instead
    # of leaving isolated islands of the previous material colour.
    color=rgb[mask].copy()
    pending=alpha>.02
    compressed=0
    for scale in (1.,.85,.68,.5,.36,.25,.16,.09,.04,0.):
        idx=np.flatnonzero(pending)
        if not len(idx):
            break
        sample=new[idx].copy()
        sample[:,1:]*=scale
        values=np.uint8(np.clip(np.rint(cv2.cvtColor(sample[None],cv2.COLOR_LAB2RGB)[0]*255),0,255))
        observed=linear_lab(values[None])[0]
        fits=(np.abs(observed[:,0]-sample[:,0])<.54)&(np.linalg.norm(observed[:,1:]-sample[:,1:],axis=1)<2.2)
        color[idx[fits]]=values[fits]
        pending[idx[fits]]=False
        if scale<1.:
            compressed+=int(fits.sum())
    after=linear_lab(color[None])[0]
    delta=np.abs(after[:,0]-l)
    safe=(delta<.54)&(alpha>.02)&~pending
    if int(safe.sum())<500:
        return rgb.copy(),dict(pixels=0,reason='out of gamut')
    output=rgb.copy()
    values=rgb[mask].copy()
    values[safe]=color[safe]
    output[mask]=values
    changed=np.any(output!=rgb,axis=2)
    check(not (changed&~mask).any())
    return output,dict(pixels=int(changed.sum()),max_light=round(float(delta[safe].max()),5),compressed=compressed,
        before=before.tolist(),after=np.median(after[safe,1:],axis=0).tolist(),levels=light.round(4).tolist())


def edge_strands(gray,rgb,where,owner,grid,raw,screen,coloured,person,rect,size):
    """Parsers often leave a narrow unlabelled rim at the page cut. Never bridge the next contour."""
    check(gray.shape==where.shape==owner.shape==raw.shape[1:]==screen.shape[1:]==coloured.shape[1:]
          and where.dtype==bool and rgb.shape==(*gray.shape,3))
    x,y,r,b=rect
    h,w=size
    check(0<=x<r<=w and 0<=y<b<=h and (b-y,r-x)==where.shape)
    touch=(x==0,r==w,y==0,b==h)
    if not any(touch):
        return where.copy()
    skin=(np.isin(raw,[1,2,4,5,6,7,8,9,10]).sum(0)
          +np.isin(screen,[1,2,4,5,6,7,8,9,10]).sum(0)
          +np.isin(coloured,[1,2,4,5,6,7,8,9,10]).sum(0))
    d=grid[:,:,2]-grid[:,:,[0,1,3]].max(2)
    eligible=((owner==0)|(owner==person))&(d>.37)&(skin==0)
    lab=linear_lab(rgb)
    out=where.copy()
    width=min(10,max(3,round(min(h,w)*.007)))
    for k,hit in enumerate(touch):
        if not hit:
            continue
        def strip(a):
            p=a if k<2 else np.swapaxes(a,0,1)
            if k%2:
                p=p[:,::-1]
            return p[:,:width+4]
        m=strip(where)
        pos=np.argmax(m,axis=1)
        cols=np.arange(m.shape[1])
        area=cols[None,:]<pos[:,None]
        anchor=(pos>0)&(pos<=width)&(m.sum(axis=1)>=4)
        safe=strip(eligible)
        patch=strip(lab)
        delta=np.linalg.norm(patch-patch[np.arange(len(m)),pos][:,None],axis=-1)
        smooth=strip(cv2.GaussianBlur(gray,(0,0),1.0))
        ramp=np.abs(smooth.astype('f')-smooth[np.arange(len(m)),pos][:,None])
        ok=(safe&(delta<17)&(ramp<55))|(~area)
        add=area&anchor[:,None]&ok.all(1)[:,None]
        strip(out)[add]=True
    return out


def fringe(gray,rgb,where,owner,raw,screen,coloured,person,rect,head):
    """Reconnect short gaps at the boundary of an already matched hair mass.

    A hue match by itself is insufficient. Work inside the head and require
    affirmative parser votes, an unbroken path, and no competing owner.
    """
    check(gray.shape==where.shape==owner.shape==raw.shape[1:]==screen.shape[1:]==coloured.shape[1:]
          and where.dtype==bool and rgb.shape==(*gray.shape,3))
    x,y,r,b=rect
    l,t,u,a=head
    h,w=a-t,u-l
    check((b-y,r-x)==where.shape and h>0 and w>0)
    if where.sum()<650:
        return where.copy()
    lab=linear_lab(rgb)
    anchors=where&(lab[:,:,0]>30)&(lab[:,:,0]<89)&((raw==3).sum(0)>=2)
    if anchors.sum()<640:
        return where.copy()
    ab=np.median(lab[anchors,1:],axis=0)
    chroma=float(np.linalg.norm(ab))
    if chroma<13.:
        return where.copy()
    unit=ab/chroma
    power=np.linalg.norm(lab[:,:,1:],axis=2)
    angle=(lab[:,:,1:]@unit)/np.maximum(power,1.)
    # An unstable hue cannot safely bridge an interruption in the mask.
    if np.median(angle[anchors])<.87:
        return where.copy()
    yy,xx=np.ogrid[y:b,x:r]
    full=np.concatenate([raw,screen,coloured])
    evidence=(full==3).sum(0)
    blocker=(np.isin(full,[1,2,4,5,6,8,9,10]).sum(0)>=3)
    gap=(xx>=l-.09*w)&(xx<=u+.085*w)&(yy>t-.09*h)&(yy<a+.05*h)
    gap&=((owner==0)|(owner==person))&(evidence>=2)&~blocker
    gap&=(power>max(14.,.45*chroma))&(angle>.86)&(lab[:,:,0]>23)&(gray>35)
    radius=min(28,max(4,round(.038*min(h,w))))
    new=where.copy()
    for _ in range(radius):
        before=new.sum()
        new|=gap&(cv2.dilate(new.astype('u1'),np.ones((3,3),'u1'))>0)
        if new.sum()==before:
            break
    if new.sum()>1.12*where.sum():
        return where.copy()
    return new
