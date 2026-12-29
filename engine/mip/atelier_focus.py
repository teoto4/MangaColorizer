"""Local regions for a second MOSS pass over a verified generated illustration."""
from pathlib import Path
import numpy as np
from PIL import Image
from .runtime import digest,local,fingerprint


def require(condition):
    if not condition:
        raise ValueError('Проверьте источник, разрешение и области локального прохода.')


def sources(root,recipe,controls):
    """Include source pages from older portraits and any illustration adapter."""
    from . import atelier_store as store, atelier_adapter
    pages = {v['sha256'] for v in recipe['references'].values()}
    if 'art_adapter' in recipe:
        info = atelier_adapter.proof(root,recipe['book'],controls,recipe['art_adapter'])
        folder = local(root/'Logs/atelier',Path(info['file'])).parent
        data = store.read(folder/'train.json')['dataset']
        pages.update(i['sha256'] for i in data['samples'] if i['split']=='train')
    for spec in recipe.get('portraits',{}).values():
        _,earlier = origin(root,recipe['book'],controls,spec,portrait=True)
        pages.update(earlier)
    return pages


def origin(root,book,controls,focus,*,portrait=False):
    """Only take a first-generation MOSS PNG. No edits to originals or chains of drafts."""
    from . import atelier_store as store
    folder = root/'Logs/atelier'
    src = local(folder,Path(focus['file']))
    require(src.parent.parent==folder.resolve() and src.parent.name.startswith('study-')
            and src.suffix=='.png' and digest(src)==focus['sha256'])
    plan = store.read(src.parent/'plan.json')
    result = store.read(src.parent/'result.json')
    recipe = plan['recipe']
    require(result['plan']==fingerprint(plan) and recipe['book']==book and recipe['engine']=='moss4'
            and all('focus' not in job for job in recipe['jobs'])
            and any(row['file']==src.name and row['sha256']==focus['sha256'] for row in result['frames']))
    require(not portrait or not recipe.get('portraits'))
    pages = sources(root,recipe,controls)
    require(bool(controls) and not pages.intersection(controls)
            and set(controls)<={r['sha256'] for r in recipe['holdout']})
    return src,pages


def window(focus,w,h):
    """Optional magnification for diffusion only. Canvas coordinates never change."""
    zoom = focus.get('zoom',1)
    if 'window' not in focus:
        require(type(zoom) is int and zoom==1)
        return (0,0,w,h),zoom
    l,t,r,b = focus['window']
    require(type(zoom) is int and 2<=zoom<=4 and
            all(type(v) is int for v in (l,t,r,b)) and 0<=l<r<=w and 0<=t<b<=h)
    a,d = (r-l)*zoom,(b-t)*zoom
    require(min(a,d)>=512 and max(a,d)<=1536 and a%32==d%32==0 and a*d<=1280*1024)
    for x,y,rx,ry in focus['ellipses']:
        require(min(x-l-1.22*rx,r-x-1.22*rx,y-t-1.22*ry,b-y-1.22*ry)>=8)
    return (l,t,r,b),zoom


def fields(focus,w,h):
    """Nested feathered ellipses. Sampling has context outside the strict output boundary."""
    boxes = focus['ellipses']
    strength = focus['denoise']
    require(isinstance(boxes,list) and 1<=len(boxes)<=8 and
            type(strength) in (float,int) and .25<=strength<=1)
    y,x = np.ogrid[:h,:w]
    noise = np.zeros((h,w),'f')
    alpha = np.zeros_like(noise)
    for box in boxes:
        cx,cy,rx,ry = box
        require(all(type(v) is int for v in box) and min(rx,ry)>=24 and
                0<=cx-rx<cx+rx<=w and 0<=cy-ry<cy+ry<=h)
        d = np.sqrt(((x+.5-cx)/rx)**2+((y+.5-cy)/ry)**2)
        np.maximum(noise,np.clip((1.22-d)*5.,0.,1.),out=noise)
        t = np.clip((1.-d)*3.5,0.,1.)
        np.maximum(alpha,t*t*(3.-2.*t),out=alpha)
    require(0<np.count_nonzero(alpha)<=w*h*.4)
    window(focus,w,h)
    return noise,alpha


def prepare(folder,job,vae,torch):
    cfg = job['focus']
    src = local(folder,Path('parent-'+Path(job['output']).stem+'.png'))
    require(digest(src)==cfg['sha256'])
    w,h = job['width'],job['height']
    with Image.open(src) as im:
        require(im.format=='PNG' and im.mode=='RGB' and im.size==(w,h))
        rgb = np.array(im)
    noise,alpha = fields(cfg,w,h)
    bounds,zoom = window(cfg,w,h)
    source = rgb
    if zoom>1:
        l,t,r,b = bounds
        size = ((r-l)*zoom,(b-t)*zoom)
        source = np.asarray(Image.fromarray(rgb).crop(bounds).resize(size,Image.Resampling.LANCZOS))
        noise = np.array(Image.fromarray(noise[t:b,l:r]).resize(size,Image.Resampling.BILINEAR))
    latent = vae.encode(torch.from_numpy(source.astype('f')/255.)[None])
    require(list(latent.shape)==[1,128,source.shape[0]//16,source.shape[1]//16])
    return latent,torch.from_numpy(noise)[None],(rgb,alpha,bounds,zoom)


def finish(source,generated):
    original,alpha = source[:2]
    detail = {}
    if len(source)>2 and source[3]>1:
        (l,t,r,b),zoom = source[2:]
        require(generated.shape==((b-t)*zoom,(r-l)*zoom,3) and
                np.count_nonzero(alpha[t:b,l:r])==np.count_nonzero(alpha))
        local_pixels = Image.fromarray(generated).resize((r-l,b-t),Image.Resampling.LANCZOS)
        generated = original.copy()
        generated[t:b,l:r] = np.asarray(local_pixels)
        detail = dict(window=[l,t,r,b],zoom=zoom)
    require(original.shape==generated.shape and original.shape[:2]==alpha.shape)
    pixels = np.rint(original+(generated.astype('f')-original)*alpha[...,None]).clip(0,255).astype('uint8')
    changed = np.any(original!=pixels,axis=2)
    require(changed.any() and not np.any(changed & (alpha==0)))
    return pixels,dict(changed=int(changed.sum()),allowed=int(np.count_nonzero(alpha)),outside=0,**detail)
