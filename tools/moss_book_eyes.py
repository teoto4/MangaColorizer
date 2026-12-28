"""Optional geometry-only eye measurement using the existing local DINO readout."""
from pathlib import Path
from uuid import uuid4
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
from mip import iris_projection as ip,iris_regions as ir,cloth_highkey as keys,cloth_iris as iris
from mip.runtime import digest,local_gpu_job,fingerprint
from mip.cloth_book import ensure
import moss_hair_balance as hb
from moss_author_set import entry,checked,read
from moss_book_flow import Pause


def sample(job,i,gray,head):
    need=keys.portrait(head['head'],head['score'])
    people=[dict(id=str(i)+'.'+label,face=need[key]) for label,key in (('F','face'),('H','head'))]
    folder=job/'eye-scans'
    folder.mkdir(exist_ok=True)
    # Tied to this exact inventory. Do not copy the full-colour cover into the model task.
    path=folder/(str(i)+'.png')
    if not path.exists():
        part=folder/('.pending-'+uuid4().hex)
        with part.open('xb') as f:
            Image.fromarray(gray).save(f,format='PNG')
        part.rename(path)
    with Image.open(path) as im:
        ensure(im.mode=='L' and im.format=='PNG' and np.array_equal(np.asarray(im),gray),
               'Изменился исходник измерения глаз.')
    return ir.sample(ROOT,path,list(gray.shape[::-1]),people)


def locate(job,revision,samples,stop):
    request=dict(samples=samples,revision=revision,device='cuda')
    spec=dict(request=request,worker=digest(ROOT/'engine/studio_iris.py'),code=digest(Path(ip.__file__)))
    dest=job/('eye-centres-'+fingerprint(spec)[:18])
    if not dest.exists():
        work=job/('.eyes-'+uuid4().hex)
        try:
            with local_gpu_job(ROOT):
                ir.execute(ROOT,work,samples,revision,stop=stop)
        except InterruptedError as exc:
            raise Pause() from exc
        work.rename(dest)
    report,maps=ir.read(ROOT,dest,request)
    ensure(len(report['sites'])==len(maps),'Не совпадает число участков глаз.')
    def describe(k):
        sets={'F':[],'H':[]}
        for site,m in zip(report['sites'],maps):
            if site['page']==k:
                sets[site['id'].rsplit('.',1)[1]].append((site,m))
        return iris.pair(sets,samples[k]['size'][::-1])
    return describe(0),describe(1),entry(dest/'result.json')


class Eyes:
    def __init__(self,lights,fields,stamp,stop):
        self.lights=lights
        self.stop=stop
        self.fields=fields
        self.stamp=stamp
        self.config={}
        self.profile=None
        if not lights.cases:
            return
        revision=ip.active(ROOT)
        if not revision:
            return
        encoders=ip.sl.model_files(ROOT)
        ip.read_version(ROOT,revision,encoders)
        self.profile=revision
        self.config=dict(version=iris.VERSION,profile=revision,encoder=encoders,worker=digest(ROOT/'engine/studio_iris.py'),
                         script=digest(Path(__file__)),code=[digest(Path(m.__file__)) for m in (ip,ir,iris)])

    def verify(self,audit):
        ensure(self.profile and self.profile==audit['revision'],'Изменились параметры глаз.')
        path=checked(audit['source'],self.lights.job)
        request=read(path.parent/'task.json')
        report,_=ir.read(ROOT,path.parent,request)
        ensure(report['profile']==self.profile,'Несовместимый профиль глаз.')

    def apply(self,i,gray,image,marks,paper):
        light=self.lights
        if not self.profile or i not in light.cases:
            return image,marks,None
        note,doc,setup=light.cases[i]
        # Both views must already have been recognised on unmodified scans.
        ensure(light.source is not None and light.faces==setup['faces'],'Нет доказательства личности.')
        j=note['portrait']
        row=light.rows[j]
        position=light.ids.index(i)
        heads=light.seq[position][0]['heads']
        addresses=[k for k,r in enumerate(light.rows) if r['page']==position]
        if min(row['head'][2]-row['head'][0],row['head'][3]-row['head'][1])<215:
            return image,marks,None
        candidates=[(v,m) for v,m in hb.evidence(self.fields,i,self.stamp,heads) if addresses[v['local']]==j]
        if len(candidates)!=1:
            return image,marks,None
        face,parts=candidates[0]
        votes=np.zeros_like(gray)
        x,y,r,b=face['rect']
        votes[y:b,x:r]=np.isin(parts,[4,5]).sum(0)
        if (votes>=2).sum()<800:
            return image,marks,None
        cover=setup['reference']['cover']
        first=next(k for k in light.ids if light.source.rows[k]['sha256']==cover['sha256'])
        source=light.source.image(first)
        with Image.open(checked(cover,ROOT/'input')) as pic:
            rgb=np.asarray(pic.convert('RGB'))
        candidates=[r for r in light.seq[light.ids.index(first)][0]['heads'] if r['score']>=.65]
        if len(candidates)!=1:
            return image,marks,None
        reference,target,evidence=locate(light.job,self.profile,[sample(light.job,first,source,candidates[0]),
                                  sample(light.job,i,gray,row)],self.stop)
        curve=iris.palette(rgb,reference)
        proposed=iris.render(gray,image,(marks>0)|(paper>0),votes,target,curve)
        if proposed is None:
            return image,marks,None
        result,active,detail=proposed
        audit=dict(role='colour-hypothesis',revision=self.profile,source=evidence,cover=cover,portrait=j,
                   palette=curve,regions=detail,pixels=int(active.sum()))
        output=marks.copy()
        output[active]=9
        return result,output,audit
