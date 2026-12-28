"""Read local observation receipts and write only completed small detector masks."""
from pathlib import Path
import os
import sys
import time
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from mip import ink_parts as ip
from mip import ink_locator as locator
from mip import ink_protect as protection
from mip.runtime import local,digest,fingerprint
from mip.cloth_book import ensure,child
from moss_author_set import entry,read,write


class Observations:
    def __init__(self,home,stop=lambda:False):
        import onnxruntime as rt
        self.home=local(ROOT/'Logs',home)
        self.home.mkdir(exist_ok=True,parents=True)
        self.model=None
        self.stop=stop
        self.recipe=dict(schema=ip.VERSION,script=digest(Path(ip.__file__)),opencv=ip.cv2.__version__,
                         revision=ip.REVISION,backend='CPUExecutionProvider',runtime=rt.__version__)

    def observe(self,image,variant,side=1280):
        if self.stop():
            raise InterruptedError('Распознавание приостановлено')
        guarded=variant=='protect'
        recipe=dict(self.recipe,revision=protection.REVISION,guard=digest(Path(protection.__file__))) if guarded else self.recipe
        data=dict(recipe=recipe,image=ip.pixels_key(image),size=list(image.shape),
                  weight=(protection.WEIGHT if guarded else ip.WEIGHTS[variant])[2],model=variant,side=side)
        key=fingerprint(data)
        dest=child(self.home,key)
        if not dest.exists():
            if not self.model or self.model.variant!=variant:
                self.model=None
                self.model=protection.Network(ROOT) if guarded else ip.Network(ROOT,variant)
            start=time.monotonic()
            detections=self.model(image,side)
            temp=child(self.home,'.partial-'+uuid4().hex)
            temp.mkdir()
            rows=[]
            with (temp/'masks.npz').open('xb') as f:
                arrays={}
                for j,part in enumerate(detections):
                    arrays[str(j)]=part.probability
                    rows.append(dict(box=list(part.box),score=part.score,category=part.category))
                np.savez_compressed(f,**arrays)
            write(temp/'receipt.json',dict(metadata=data,sha256=digest(temp/'masks.npz'),labels=rows,
                                           seconds=round(time.monotonic()-start,4)))
            try:
                temp.rename(dest)
            except OSError:
                if not dest.exists():
                    raise
        receipt=child(dest,'receipt.json')
        masks=child(dest,'masks.npz')
        stored=read(receipt)
        ensure(stored['metadata']==data and stored['sha256']==digest(masks),
               'Нарушена связь между исходником и масками.')
        output=[]
        h,w=image.shape[:2]
        with np.load(masks,allow_pickle=False)as f:
            ensure(len(stored['labels'])==len(f.files)<=96,'Не совпадает количество масок.')
            for j,row in enumerate(stored['labels']):
                left,top,right,bottom=row['box']
                v=f[str(j)]
                ensure(all(type(t)is int for t in row['box']) and 0<=left<right<=w and 0<=top<bottom<=h
                       and v.shape==(bottom-top,right-left)and v.dtype==np.uint8
                       and type(row['category'])is int and 0<=row['category']<len(protection.LABELS if guarded else ip.NAMES)
                       and .12<=row['score']<=1.,'Маска не соответствует изображению.')
                output.append(ip.Detection(row['category'],row['score'],tuple(row['box']),v))
        return output,entry(receipt)


class Locations:
    """Keep proposals from the second network completely separate from pixel masks."""
    def __init__(self,home,stop=lambda:False):
        import onnxruntime as rt
        self.home=local(ROOT/'Logs',home)
        self.home.mkdir(exist_ok=True,parents=True)
        self.stop=stop
        self.net=None
        self.recipe=dict(schema=locator.VERSION,script=digest(Path(locator.__file__)),
                         geometry=digest(Path(ip.__file__)),opencv=ip.cv2.__version__,
                         revision=locator.REVISION,backend='CPUExecutionProvider',runtime=rt.__version__)

    def observe(self,image,side=960):
        if self.stop():
            raise InterruptedError('Распознавание приостановлено')
        data=dict(recipe=self.recipe,image=ip.pixels_key(image),size=list(image.shape),
                  weight=locator.WEIGHT[2],side=side)
        dest=child(self.home,fingerprint(data)+'.json')
        if not dest.exists():
            if self.net is None:
                self.net=locator.Network(ROOT)
            start=time.monotonic()
            rows=[dict(category=obj.category,score=obj.score,box=list(obj.box)) for obj in self.net(image,side)]
            temp=child(self.home,'.partial-'+uuid4().hex)
            write(temp,dict(metadata=data,labels=rows,checksum=fingerprint([data,rows]),
                            seconds=round(time.monotonic()-start,4)))
            try:
                temp.rename(dest)
            except OSError:
                if not dest.exists():
                    raise
        report=read(dest)
        rows=report['labels']
        ensure(report['metadata']==data and len(rows)<=96 and report['checksum']==fingerprint([data,rows]),
               'Рамки не соответствуют исходнику.')
        out=[]
        h,w=image.shape[:2]
        for item in rows:
            x,y,r,b=item['box']
            ensure(all(type(t)is int for t in (x,y,r,b,item['category']))
                   and 0<=x<r<=w and 0<=y<b<=h and item['category'] in (1,2,3) and .10<=item['score']<=1.,
                   'Рамка выходит за границы изображения.')
            out.append(locator.Witness(item['category'],item['score'],(x,y,r,b)))
        return out,entry(dest)
