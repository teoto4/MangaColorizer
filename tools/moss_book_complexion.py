"""Apply one measured optional skin profile to a confirmed local colour job."""
from pathlib import Path
import numpy as np
from mip.cloth_book import ensure
from mip.runtime import digest
from mip import cloth_contracts as rules,cloth_complexion as method,cloth_memory,cloth_colour,wardrobe
from moss_author_set import entry,read,checked
from moss_author_scores import pixels
from moss_wardrobe_index import Owners,Scans
import moss_author_complexion as learner
import moss_hair_balance as hb


def available(flow,adapter):
    return not getattr(flow,'preserve_skin',False) and learner.sibling(adapter).is_file()


def guards(gray,guide,regions,portraits,paper,marks):
    ensure(guide.shape==regions.shape==paper.shape==marks.shape==gray.shape,'Неверный размер защитной маски.')
    protected=((paper>0)|(marks>0)|(guide>=2)|(regions>0))
    return protected|method.details(gray.shape,portraits)


class Complexion:
    def __init__(self,flow,adapter,table,ready,fields,stamp):
        self.config={}
        if not available(flow,adapter):
            return
        self.job=job=flow.job
        path=learner.sibling(adapter)
        doc=read(path)
        self.curve=learner.verify(doc,rules.portable(adapter))
        self.key=doc['signature']
        self.source=Scans(job/'fields')
        self.people=Owners(self.source,job/'people')
        ensure(read(self.source.home/'plan.json')['model']==doc['head'] and stamp==digest(fields/'setup.json'),
               'Несовместимые признаки профиля кожи.')
        self.table=table
        self.fields=fields
        self.stamp=stamp
        self.config=dict(profile=entry(path),script=digest(Path(__file__)),owners=self.people.key,
                         code=[digest(Path(m.__file__)) for m in
                               (method,cloth_memory,cloth_colour,wardrobe,learner,hb)],
                         sources=[dict(i=k,field=entry(self.source.home/f'{k:04d}.json'),
                                       owner=entry(self.people.home/f'{k:04d}.json'),
                                       guide=table[k]['guide_sha'],policy=table[k]['policy'])
                                  for k in sorted(ready)])

    def verify(self,notes,marks):
        ensure(self.config and notes['profile']==self.key and
               notes['pixels']==int((marks==10).sum()) and 0<=notes['max_light']<=.58 and
               0<=notes.get('max_colour',0.)<=9,'Неверная запись профиля кожи.')

    def apply(self,i,gray,rgb,marks,paper):
        if not self.config:
            return rgb,marks,None
        row=self.table[i]
        folder=self.job/row['fields']/str(i)
        receipt=folder/'guide.json'
        ensure(digest(receipt)==row['guide_sha'] and np.array_equal(self.source.image(i),gray),
               'Для оттенка кожи выбран другой исходник.')
        guide=read(receipt)
        label=pixels(checked(guide['mask'],folder),'L')
        regions=np.zeros_like(label)
        if row['policy']:
            folder=self.job/row['controls']/str(i)
            record=folder/'regions.json'
            ensure(digest(record)==row['policy'],'Изменились маски одежды.')
            regions=pixels(checked(read(record)['regions'],folder),'L')
        meta,owner,_=self.people.load(i)
        portraits=hb.evidence(self.fields,i,self.stamp,meta['heads'])
        exclude=guards(gray,label,regions,portraits,paper,marks)
        out,mask,stats=method.apply(gray,rgb,self.source.field(i)[1],exclude,self.curve,owner)
        updated=marks.copy()
        updated[mask]=10
        stats['profile']=self.key
        self.verify(stats,updated)
        return out,updated,stats
