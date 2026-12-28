"""Apply one measured optional skin profile to a confirmed local colour job."""
from pathlib import Path
import numpy as np
from mip.cloth_book import ensure
from mip.runtime import digest
from mip import cloth_contracts as rules,cloth_complexion as method,cloth_memory,cloth_colour,wardrobe
from mip import cloth_hatching as accent
from moss_author_set import entry,read,checked
from moss_author_scores import pixels
from moss_wardrobe_index import Owners,Scans
import moss_author_complexion as learner
import moss_author_hatching as blush
import moss_hair_balance as hb


def available(flow,adapter):
    return not getattr(flow,'preserve_skin',False) and learner.sibling(adapter).is_file()


def guards(gray,guide,regions,portraits,paper,marks):
    ensure(guide.shape==regions.shape==paper.shape==marks.shape==gray.shape,'Неверный размер защитной маски.')
    protected=((paper>0)|(marks>0)|(guide>=2)|(regions>0))
    return protected|method.details(gray.shape,portraits)


def compose(initial,prior,current,region):
    """Bound the *total* lightness change, including the earlier skin adjustment."""
    if not region.any():
        return prior.copy(),region.copy(),0.
    ys,xs=np.where(region)
    area=np.s_[max(0,ys.min()-2):ys.max()+3,max(0,xs.min()-2):xs.max()+3]
    lab=cloth_colour.linear_lab(prior[area])
    original=cloth_colour.linear_lab(initial[area])
    proposal=current[area].copy()
    selected=region[area]
    initial_l=original[:,:,0]
    prior_l=lab[:,:,0]
    def outside(pic):
        actual=cloth_colour.linear_lab(pic)[:,:,0]
        return (np.abs(actual-initial_l)>.57)|(np.abs(actual-prior_l)>.57)
    pending=outside(proposal)&selected
    for rate in (.82,.64,.47,.29,.15,0.):
        if not pending.any():
            break
        source=prior[area][pending].astype('f')
        proposal[pending]=np.rint(source+(current[area][pending]-source)*rate).astype('uint8')
        pending&=outside(proposal)
    proposal=accent.limit_transition(lab,cloth_colour.linear_lab(proposal),prior[area],proposal,selected)
    refused=outside(proposal)&selected
    # Reversing the entire base correction is not a new accent.
    refused|=selected&np.all(proposal==initial[area],axis=2)
    proposal[refused]=prior[area][refused]
    result=prior.copy()
    result[area]=proposal
    actual=np.any(result!=prior,2)
    wardrobe.check(not (actual&~region).any())
    light=0.
    if actual.any():
        light=float(np.abs((cloth_colour.linear_lab(proposal)[:,:,0]-initial_l)[actual[area]]).max())
        wardrobe.check(light<=.58)
    return result,actual,round(light,5)


def composite(gray,rgb,grid,portraits,veto,owner,curve,profile=None):
    """The base curve reserves expressive details, the accent needs actual parallel strokes."""
    exclude=veto|method.details(gray.shape,portraits)
    out,mask,stats=method.apply(gray,rgb,grid,exclude,curve,owner)
    active=np.zeros_like(mask)
    if profile is not None:
        candidate,area,detail=accent.apply(gray,out,grid,portraits,veto,profile)
        out,active,light=compose(rgb,out,candidate,area)
        faces=[]
        for item in detail['faces']:
            x,y,r,b=item['head']
            count=int(active[y:b,x:r].sum())
            if count:
                faces.append(dict(head=item['head'],lines=item['lines'],pixels=count))
        stats['hatching']=dict(faces=faces,pixels=int(active.sum()),covered=int((active&mask).sum()),
                               max_light=light)
    ensure(not (veto&(mask|active)).any() and np.array_equal(mask|active,np.any(out!=rgb,2)),
           'Неверная граница оттенков кожи.')
    return out,mask,active,stats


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
        self.accents=None
        path=blush.sibling(adapter)
        if not getattr(flow,'preserve_accents',False) and path.is_file():
            spec=read(path)
            self.accents=blush.verify(spec,rules.portable(adapter))
            setup=read(fields/'setup.json')
            ensure(spec['method']==digest(Path(accent.__file__)) and
                   spec['parser']=={k:setup[k] for k in ('parser','net','masks')},
                   'Другой детектор или несовместимый профиль штриховки.')
            self.accent_key=spec['signature']
            self.config['hatching']=dict(profile=entry(path),method=spec['method'],
                                         reader=digest(Path(blush.__file__)))

    def verify(self,notes,marks):
        extra=notes.get('hatching')
        covered=0
        if self.accents is not None:
            ensure(extra and extra['signature']==self.accent_key and
                   extra['pixels']==int((marks==11).sum())==sum(x['pixels'] for x in extra['faces'])
                   and 0<=extra['covered']<=min(extra['pixels'],notes['pixels'])
                   and 0<=extra['max_light']<=.58,'Неверная запись акцентов лица.')
            for item in extra['faces']:
                x,y,r,b=item['head']
                ensure(0<=x<r<=marks.shape[1] and 0<=y<b<=marks.shape[0] and item['lines']>=5 and
                       0<item['pixels']==int((marks[y:b,x:r]==11).sum()),'Неверные границы штриховки.')
            covered=extra['covered']
        else:
            ensure(extra is None and not (marks==11).any(),'Штриховка без профиля.')
        ensure(self.config and notes['profile']==self.key and
               notes['pixels']==int((marks==10).sum())+covered and 0<=notes['max_light']<=.58 and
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
        portraits=list(hb.evidence(self.fields,i,self.stamp,meta['heads']))
        veto=(paper>0)|(marks>0)|(label>=2)|(regions>0)
        out,mask,active,stats=composite(gray,rgb,self.source.field(i)[1],portraits,
                                        veto,owner,self.curve,self.accents)
        updated=marks.copy()
        updated[mask]=10
        if self.accents is not None:
            updated[active]=11
            stats['hatching']['signature']=self.accent_key
        stats['profile']=self.key
        self.verify(stats,updated)
        return out,updated,stats
