"""Private, explicitly scoped MOSS-Base illustration adapters. No colourist or auto-discovery."""
from pathlib import Path
import math
import re
from .runtime import digest, fingerprint, local

FORMAT = 'atelier-moss-base-qkvo-1'
BASE = 'cacd158728a1fb9e57c408a922b54752ec71fceb566b3821269927964e62b41f'


def check(ok):
    if not ok:
        raise ValueError('Проверьте разделение исходников, размеры и версию адаптера MOSS Base.')


def samples(root, manifest):
    """Check page split before using crops. Only local source pages from the named work."""
    from PIL import Image, ImageDraw, ImageFilter
    book = local(root/'input', Path(manifest['book']))
    check(book.is_dir() and book != (root/'input').resolve())
    seen, splits, hashes = set(), {'train':set(), 'val':set()}, {}
    rows = manifest['samples']
    check(3 <= len(rows) <= 128 and manifest['holdout'])
    for row in rows:
        key, split = row['id'], row['split']
        check(re.fullmatch('[a-z][a-z0-9_-]{0,40}',key) and key not in seen and split in splits)
        seen.add(key)
        path = local(book,Path(row['page']))
        check(path.suffix.lower() in {'.png','.jpg','.jpeg','.webp'} and
              isinstance(row['caption'],str) and 0 < len(row['caption'].strip()) <= 1400)
        if path not in hashes:
            hashes[path] = digest(path)
        sha = hashes[path]
        check(sha == row['sha256'] and (sha in manifest['holdout']) == (split == 'val'))
        splits[split].add(sha)
        l,t,r,b = row['box']
        w,h = row['size']
        with Image.open(path) as im:
            check(getattr(im,'n_frames',1) == 1 and im.getexif().get(274,1) == 1 and
                  all(type(v) is int for v in (l,t,r,b,w,h)) and
                  0 <= l < r <= im.width and 0 <= t < b <= im.height and
                  min(w,h) >= 256 and w%16 == h%16 == 0 and w*h <= 672*768 and
                  abs((r-l)*h/((b-t)*w)-1) < .055)
            crop = im.crop((l,t,r,b)).convert('RGB')
        mask = Image.new('L',crop.size,255)
        if row.get('polygon'):
            points = row['polygon']
            check(3 <= len(points) <= 128 and all(type(x) is type(y) is int and
                  l <= x <= r and t <= y <= b for x,y in points))
            mask.paste(7,(0,0,r-l,b-t))
            ImageDraw.Draw(mask).polygon([(x-l,y-t) for x,y in points],fill=255)
            mask = mask.filter(ImageFilter.GaussianBlur(4))
            check(mask.getextrema()[1] > 200)
        yield row, crop.resize((w,h),Image.Resampling.LANCZOS), mask.resize((w//16,h//16),Image.Resampling.BOX)
    check(len(splits['train']) >= 2 and splits['val'] == set(manifest['holdout']) and
          splits['train'].isdisjoint(splits['val']))


def proof(root,book,holdout,spec):
    """Bind the checkpoint, training code, held-out page hashes and dataset to a recipe."""
    from .atelier_store import read
    path = local(root/'Logs/atelier',Path(spec['file']))
    check(path.name.endswith('.safetensors') and path.is_file() and
          path.stat().st_size < 200*2**20 and digest(path)==spec['sha256'])
    plan = read(path.parent/'train.json')
    result = read(path.parent/'epochs.json')
    run = fingerprint(plan)
    data = plan['dataset']
    check(plan['format']==FORMAT and plan['base']==BASE and
          plan['trainer']==digest(root/'tools/atelier_train_moss.py') and
          plan['loader']==digest(Path(__file__)) and
          data['book']==book and set(holdout) and set(holdout)<=set(data['holdout']) and
          result['run']==run and result['finished'])
    for _ in samples(root,data):
        pass
    match = [r for r in result['snapshots'] if r['file']==path.name and r['sha256']==spec['sha256']]
    check(len(match)==1)
    return dict(file=path.relative_to(root/'Logs/atelier').as_posix(),sha256=spec['sha256'],
                run=run,step=match[0]['step'],first=plan['first'],rank=plan['rank'])


def attach(base,root,spec):
    """Install low-rank increments on a private patcher clone before SnapRef reads."""
    from safetensors import safe_open
    import torch
    from comfy.weight_adapter.lora import LoRAAdapter
    from .moss_author import layout
    path = local(root/'Logs/atelier',Path(spec['file']))
    check(path.suffix=='.safetensors' and path.stat().st_size < 200*2**20 and digest(path)==spec['sha256'])
    strength = float(spec['strength'])
    check(0 < strength <= 1.25 and math.isfinite(strength))
    patches, expected = {}, set()
    with safe_open(str(path),framework='pt',device='cpu') as src:
        h = src.metadata()
        check(h['format']==FORMAT and h['base']==BASE and h['run']==spec['run'] and
              all(h[k]==str(spec[k]) for k in ('step','first','rank')))
        for _,_,key,shape_a,shape_b in layout(spec['first'],spec['rank']):
            ka,kb = key+'.lora_A.weight',key+'.lora_B.weight'
            a,b = src.get_tensor(ka),src.get_tensor(kb)
            check(a.shape==shape_a and b.shape==shape_b and a.dtype==b.dtype==torch.float32 and
                  torch.isfinite(a).all() and torch.isfinite(b).all())
            patches[key+'.weight'] = LoRAAdapter({ka,kb},(b,a,spec['rank'],None,None,None))
            expected.update([ka,kb])
        check(set(src.keys())==expected)
    target = base.clone()
    check(patches and set(target.add_patches(patches,strength))==set(patches))
    return target,len(patches)
