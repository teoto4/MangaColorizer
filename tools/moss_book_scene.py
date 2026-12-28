"""Only verified cross-panel evidence may connect a flat sleeve with a shaded jacket."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import cv2
import numpy as np
import layout
from mip.runtime import Registry,digest
from mip import panel_structure,cloth_scene as scene,cloth_relight,cloth_cast as cast
from mip.cloth_book import ensure
import moss_hair_balance as hb
from moss_author_set import entry,checked,read
from moss_author_scores import pixels
from moss_wardrobe_index import Owners,Scans


class Panels:
    """Lazy and local to one volume. Never store proposed identities in its source index."""
    def __init__(self,job,table,ready):
        self.job=job
        self.config={}
        self.cases={}
        self.network=None
        self.origin=None
        self.weights=Registry(ROOT).resolve('layout')
        for i in ready:
            item=table[i]
            if not item['policy']:
                continue
            folder=job/item['fields']
            palette=read(folder/'setup.json').get('reference')
            if not palette or 'cloth' not in palette['tones']:
                continue
            rec=job/item['controls']/str(i)/'regions.json'
            guide=folder/str(i)/'guide.json'
            control=read(rec)
            state=read(guide)
            if (not any(k.get('material')=='cloth' for k in control['targets']) or
                    sum(k.get('track')==palette['track'] and k['mode']=='cloth'
                        for k in state['figures'].values())<2):
                continue
            ensure(digest(rec)==item['policy'] and control['input']==digest(guide)==item['guide_sha']
                   and ready[i]['source']==state['source'],'Использованы чужие области одежды.')
            self.cases[i]=(state,control,palette)
            self.config[str(i)]=dict(source=entry(rec),guide=entry(guide),
                     reference={k:entry(checked(palette[k],ROOT/'input')) for k in ('cover','twin')})
        if self.cases:
            self.weights.verify()
            self.config['layout']=self.weights.version()
            self.config['code']=[digest(Path(m.__file__)) for m in (layout,panel_structure,scene,cast,cloth_relight)]
            self.config['tool']=digest(Path(__file__))

    def apply(self,i,rgb):
        if i not in self.cases:
            return
        guide,spec,ref=self.cases[i]
        if self.origin is None:
            self.origin=Scans(self.job/'fields')
            self.people=Owners(self.origin,self.job/'people')
            hashes={ref[key]['sha256'] for key in ('cover','twin')}
            selected=[i for i in self.people.inputs if self.origin.rows[i]['sha256'] in hashes]
            chosen=[next(j for j in selected if self.origin.rows[j]['sha256']==h) for h in sorted(hashes)]
            self.ids,_,self.heads,dists,_=hb.chapter(self.origin,self.people,[*chosen,i])
            links=cast.anchors(self.heads,dists)
            self.match=(self.heads,links,{self.ids.index(j) for j in chosen},dists)
            self.source_hashes=hashes
            self.network=layout.new_session()
        ensure(self.source_hashes=={ref[key]['sha256'] for key in ('cover','twin')} and
               self.origin.rows[i]['sha256']==guide['source']['sha256'],'Чужая обложка или глава.')
        gray=self.origin.image(i)
        frames=[r['rect'] for r in panel_structure.recover(gray,session=self.network)
                if r['method']!='page-fallback']
        heads={j:r for j,r in enumerate(self.heads) if r['page']==self.ids.index(i)}
        windows=scene.local_frames(heads,frames,gray.shape)
        if len(windows)<2:
            return
        tags=pixels(checked(guide['mask'],self.job),'L')
        labels=pixels(checked(spec['regions'],self.job),'L')
        scores=cv2.resize(self.origin.field(i)[1],gray.shape[::-1])
        owner=cv2.resize(self.people.load(i)[1],gray.shape[::-1],interpolation=cv2.INTER_NEAREST_EXACT)
        ensure(gray.shape==rgb.shape[:2] and np.isfinite(scores).all(),'Неверная карта ткани.')
        return scene.correct(gray,rgb,owner,tags,scores,labels,spec,guide,ref,windows,self.match)
