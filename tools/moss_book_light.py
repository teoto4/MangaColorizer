"""An explicitly audited exception to chroma-only matching for a paired bright portrait."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
import cv2
from mip import cloth_cast as cast,cloth_clipped as pair,cloth_highkey,cloth_relight,cloth_colour
from mip import cloth_contracts as rules,context_backends as back,portrait_context as heads
from mip.cloth_book import ensure
from mip.runtime import digest,Registry
import moss_author_light as light
import moss_hair_balance as hb
from moss_author_set import entry,checked,read
from moss_author_scores import pixels
from moss_wardrobe_index import Owners,Scans


class Highlights:
    """Optional evidence for author lighting, restricted to colour-verified books with a cover."""
    def __init__(self,job,portraits,adapter):
        self.config={}
        self.job=job
        self.cases={}
        self.network=None
        self.source=None
        path=light.sibling(adapter)
        if not portraits or not path.is_file():
            return
        for key,p in portraits.items():
            dest=checked(p['image'],job)
            if dest.name!='colour.png':
                continue
            spec=dest.parent/'ready.json'
            ensure(digest(spec)==p['receipt'],'Неверное свидетельство портрета.')
            info=read(spec)
            chosen=[n for n in info['notes'] if pair.cover_supported(n)]
            if len(chosen)!=1:
                continue
            setup=dest.parents[1]/'setup.json'
            ensure(digest(setup)==info['setup'] and info['index']==int(key),'Портрет из другой страницы.')
            ref=read(setup)
            self.cases[int(key)]=(chosen[0],info,ref)
        if not self.cases:
            return
        card=rules.portable(adapter)
        self.observation=light.verify(read(path),card)
        weights=Registry(ROOT).resolve('identification')
        weights.verify()
        self.head=back.weights(ROOT,('head',),{},pack='portraits')['head']
        self.config=dict(profile=entry(path),script=digest(Path(__file__)),net=digest(self.head),
                         identity=weights.version(),possible=sorted(self.cases),
                         code=[digest(Path(m.__file__)) for m in
                               (cast,pair,cloth_highkey,cloth_relight,cloth_colour,light,hb,heads)])

    def start(self,i,ref):
        self.source=Scans(self.job/'fields')
        self.people=Owners(self.source,self.job/'people')
        hashes={ref['reference'][k]['sha256'] for k in ('cover','twin')}
        support=[k for k in self.people.inputs if self.source.rows[k]['sha256'] in hashes]
        picks=[next(k for k in support if self.source.rows[k]['sha256']==h) for h in sorted(hashes)]
        self.ids,self.seq,self.rows,dist,self.faces=hb.chapter(self.source,self.people,[*picks,i])
        self.links=cast.anchors(self.rows,dist)
        self.features=np.concatenate([f for _,f in self.seq if len(f)],axis=0)
        ensure(len(self.features)==len(self.rows),'Различаются изображения и признаки героев.')
        self.dark={}

    def witnesses(self,page):
        # Use the local sequence plus other original pages, with no possible feedback
        # from a previous colour pass. Distinct scan hashes were deduplicated in chapter().
        positions=[p for p in range(len(self.ids)) if abs(p-page)<=6]
        for p in positions:
            group=[(k,r) for k,r in enumerate(self.rows) if r['page']==p and k not in self.dark
                   and r['score']>=.58 and r.get('figure') and (p,r['figure']) in self.links]
            if not group:
                continue
            idx=self.ids[p]
            gray=self.source.image(idx)
            grid=cv2.resize(self.source.field(idx)[1],gray.shape[::-1])
            for k,r in group:
                self.dark[k]=pair.ink(gray,grid,r['head'])
        return {k:v for k,v in self.dark.items() if self.rows[k]['page'] in positions}

    def apply(self,i,gray,raw,image,marks,paper):
        if i not in self.cases:
            return image,marks,None
        note,info,ref=self.cases[i]
        if self.source is None:
            self.start(i,ref)
        ensure(self.faces==ref['faces'] and np.array_equal(self.source.image(i),gray)
               and np.array_equal(pixels(checked(info['input'],self.job),'RGB'),raw),'Изменился исходник портрета.')
        page=self.ids.index(i)
        j=note['portrait']
        row=self.rows[j]
        ensure(row['page']==page,'Неверный номер портрета.')
        labels=pixels(checked(info['labels'],self.job),'I;16')
        main=(labels==j+1)&(marks==3)&(paper==0)&(gray>5)
        if main.sum()<.96*note['pixels']:
            return image,marks,None
        meta,ownership,_=self.people.load(i)
        grid=cv2.resize(self.source.field(i)[1],gray.shape[::-1])
        owner=cv2.resize(ownership,gray.shape[::-1],interpolation=cv2.INTER_NEAREST_EXACT)
        missing=pair.uncovered(meta,gray,owner,grid)
        if not missing:
            return image,marks,None
        if self.network is None:
            self.network=heads.detector(self.head)
        probes=[list(heads.detect(self.network,gray,.52,side)) for side in (512,736)]
        matched=[item for item in pair.pair(meta,owner,missing,probes) if pair.paired(gray,item['head'],row['head'])]
        if len(matched)!=1:
            return image,marks,None
        item=matched[0]
        sample=heads.describe(gray,matched)
        dist=heads.affinity(sample,self.features)[:,0,1:]
        motion=pair.compare(page,item['head'],dist,self.rows,self.links,self.witnesses(page))
        if not motion or motion['track']==ref['reference']['track']:
            return image,marks,None
        region=pair.region(gray,raw,item['head'],item['figure'],owner,grid,paper)
        if region is None:
            return image,marks,None
        tile,support,_,fringe,extra=region
        if (marks[tile][support|fringe]!=0).any():
            return image,marks,None
        candidate=pair.shine(image,main,ref['curve'],note['levels'],self.observation,region)
        if candidate is None:
            return image,marks,None
        where=main.copy()
        where[tile]|=support|fringe
        candidate=pair.relief(gray,image,candidate,where)
        different=np.any(image!=candidate,2)
        ensure(not (different&(~where|(paper>0)|(gray<=5))).any(),'Изменены посторонние области портрета.')
        after=cloth_relight.structure(gray[tile],candidate[tile],support)
        before_main=cloth_relight.structure(gray,image,main)
        after_main=cloth_relight.structure(gray,candidate,main)
        if (after<max(.94,extra['registered']-.004) or
                after_main<max(.94,before_main-.004)):
            return image,marks,None
        next_marks=marks.copy()
        next_marks[different&main]=6
        next_marks[tile][different[tile]&support]=7
        next_marks[tile][different[tile]&fringe]=8
        next_marks[~np.any(candidate!=raw,2)]=0
        delta=0.
        if different.any():
            lum=[cloth_colour.linear_lab(v[different][None])[0,:,0] for v in (candidate,image)]
            delta=float(np.max(np.abs(lum[0]-lum[1])))
        audit=dict(role='style-hypothesis',source_count=self.observation['source_count'],portrait=j,detected=item,
                   identity=motion,cover=ref['reference']['track'],local=extra,portrait_before=before_main,
                   portrait_after=after_main,local_after=after,peak_change=round(delta,4),pixels=int(different.sum()))
        return candidate,next_marks,audit
