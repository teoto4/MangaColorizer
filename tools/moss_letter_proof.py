"""An isolated, optional CPU worker for witnessed Russian type. Never persist transcripts."""
from pathlib import Path
import argparse
import sys
import uuid
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]


def assess(reader,scan,image):
    import numpy as np
    from PIL import Image
    from mip import reader_system as system,reader_votes as rv,cloth_lettering as lettering

    def gray(rgb):
        return np.asarray(Image.fromarray(rgb).convert('L'))

    def token(a,box):
        l,t,r,b=box
        return reader.predict(a[max(0,t-2):b+2,max(0,l-2):r+2],pad=.1)

    n=0
    evidence={}
    for line in system.recognize(scan)['lines']:
        for word in line['words']:
            l,t,r,b=word['box']
            label=rv.canonical(word['text'])
            if len(label)<3 or not rv.has_russian(label) or b-t<9:
                continue
            n+=1
            rect=l,t,r,b
            tested=token(scan,rect)
            if rv.canonical(tested['text'])==label and tested['ctc_mean']>=.88:
                evidence[rect]=label
    records=[(k,'Ё' in v or 'Й' in v) for k,v in evidence.items()]
    out,mask,stats=lettering.restore_witnessed(scan,image,records)
    first,second=gray(image),gray(out)
    def score(a,k):
        return rv.canonical(token(a,k)['text'])==evidence[k]
    audit=[dict(box=k,before=score(first,k),after=score(second,k)) for k in evidence]
    # One low-contrast letter should not erase a verified repair in a different
    # paragraph. Restore the complete OCR window to its previous RGB pixels and
    # read it and any overlapping neighbour again. Refuse an unstable page.
    declined=[]
    for _ in range(3):
        losses=[r['box'] for r in audit if r['before'] and not r['after']]
        if not losses:
            break
        changed=np.zeros_like(mask)
        for l,t,r,b in losses:
            a=np.s_[max(0,t-4):b+4,max(0,l-4):r+4]
            changed[a]|=mask[a]
            out[a]=image[a]
            mask[a]=False
        declined.extend(losses)
        if not changed.any():
            break
        second=gray(out)
        for rec in audit:
            l,t,r,b=rec['box']
            if changed[max(0,t-2):b+2,max(0,l-2):r+2].any():
                rec['after']=score(second,rec['box'])
    stats.update(pixels=int(mask.sum()),reverted=declined)
    stats.update(windows=n,verified=len(evidence),audit=audit,before=sum(r['before'] for r in audit),
                 after=sum(r['after'] for r in audit))
    # Abort the entire optional page edit on any residual regression.
    if any(row['before'] and not row['after'] for row in audit):
        stats.update(rollback=True,pixels=0,after=stats['before'])
        for row in audit:
            row['after']=row['before']
        return image,np.zeros_like(mask),stats
    if not np.array_equal(mask,np.any(out!=image,axis=2)) or not np.all(out[mask]==scan[mask,None]):
        raise ValueError('Print change outside accepted ink')
    stats.update(rollback=False)
    return out,mask,stats


def main(args):
    # This file is run as a separate process. Never prepare on the rendering/UI process.
    from mip import reader_system as system
    system.prepare()
    import cv2
    from PIL import Image
    import numpy as np
    from mip import reader_recognizer as rec,reader_votes as votes,cloth_lettering as letters
    from mip.runtime import digest,local
    from moss_author_set import entry,checked,read,write
    from moss_author_scores import pixels
    from mip.wardrobe import check
    base=local(ROOT/'Logs',args.job)
    job=local(base,args.plan)
    plan=read(job)
    home=local(base,args.output)
    weights=ROOT/'models/reader'
    reader=rec.Reader((weights/'inference.onnx').read_bytes(),(weights/'inference.yml').read_bytes())
    spec=dict(version='moss-letter-1',plan=entry(job),program=digest(Path(__file__)),
              code=[digest(Path(m.__file__)) for m in (system,rec,votes,letters)],cv=cv2.__version__,
              numpy=np.__version__,provider=reader.version,reader=rec.WEIGHTS,alphabet=rec.CONFIG,
              windows=list(sys.getwindowsversion()[:3]))
    check(plan['pages'] and len({p['index'] for p in plan['pages']})==len(plan['pages']))
    home.mkdir(exist_ok=True)
    guard=home/'setup.json'
    if guard.is_file():
        check(read(guard)==spec)
    else:
        write(guard,spec)
    for row in plan['pages']:
        if (base/'STOP').exists() or (home/'STOP').exists():
            return
        i=row['index']
        check(isinstance(i,int) and 0<=i<=100000)
        original=checked(row['scan'],ROOT/'Logs')
        raw=checked(row['input'],base)
        dest=home/str(i)
        proof=dest/'ready.json'
        if proof.exists():
            prior=read(proof)
            check(prior['index']==i and prior['setup']==digest(guard) and
                  prior['scan']==row['scan'] and prior['input']==row['input'])
            checked(prior['result'],dest if prior['new'] else base)
            checked(prior['labels'],dest)
            print('Reuse',i)
            continue
        check(not dest.exists())
        for path in (original,raw):
            with Image.open(path) as im:
                check(im.format=='PNG' and im.width*im.height<=system.MAX_PIXELS)
        gray=pixels(original,'L')
        rgb=pixels(raw,'RGB')
        check(gray.shape==rgb.shape[:2])
        out,mask,info=assess(reader,gray,rgb)
        info['memory']=system.check()
        stage=home/('.partial-'+uuid.uuid4().hex)
        stage.mkdir(exist_ok=False)
        def save(name,image):
            with (stage/name).open('xb') as f:
                Image.fromarray(image).save(f,format='PNG')
            return dict(file=(dest/name).relative_to(ROOT).as_posix(),sha256=digest(stage/name))
        labels=save('changes.png',mask.astype('uint8')*255)
        new=bool(mask.any())
        result=save('colour.png',out) if new else row['input']
        write(stage/'ready.json',dict(index=i,setup=digest(guard),scan=row['scan'],input=row['input'],
                                       new=new,labels=labels,result=result,notes=info))
        stage.rename(dest)
        print(i,info['verified'],info['accepted'],info['before'],info['after'],info['rollback'],flush=True)
        del gray,rgb,out,mask


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('job','plan','output'):
        parser.add_argument(name,type=Path)
    try:
        main(parser.parse_args())
    except Exception as error:
        from mip import reader_system as system
        if not isinstance(error,(system.Deferred,system.LanguageUnavailable)):
            raise
        print('Local OCR unavailable or deferred',type(error).__name__)
        raise SystemExit(75)
