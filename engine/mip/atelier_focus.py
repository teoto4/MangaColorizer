"""Local regions for a second MOSS pass over a verified generated illustration."""
from pathlib import Path
import numpy as np
from PIL import Image
from .runtime import digest,local,fingerprint


def require(condition):
    if not condition:
        raise ValueError('Проверьте источник, разрешение и области локального прохода.')


def origin(root,book,controls,focus):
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
    pages = {v['sha256'] for v in recipe['references'].values()}
    require(bool(controls) and not pages.intersection(controls)
            and set(controls)<={r['sha256'] for r in recipe['holdout']})
    return src,pages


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
    latent = vae.encode(torch.from_numpy(rgb.astype('f')/255.)[None])
    require(list(latent.shape)==[1,128,h//16,w//16])
    return latent,torch.from_numpy(noise)[None],(rgb,alpha)


def finish(source,generated):
    original,alpha = source
    require(original.shape==generated.shape and original.shape[:2]==alpha.shape)
    pixels = np.rint(original+(generated.astype('f')-original)*alpha[...,None]).clip(0,255).astype('uint8')
    changed = np.any(original!=pixels,axis=2)
    require(changed.any() and not np.any(changed & (alpha==0)))
    return pixels,dict(changed=int(changed.sum()),allowed=int(np.count_nonzero(alpha)),outside=0)
