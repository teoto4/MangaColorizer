"""Late, reversible colour adjustment using the frozen print-only feature readout."""
from pathlib import Path
import numpy as np
from mip import cloth_contracts as rules, cloth_tones as tones, cloth_colour, moss_light, press_light, wardrobe
from mip.cloth_book import ensure,child
from mip.runtime import digest,fingerprint
from moss_author_set import entry,read,checked
from moss_author_scores import pixels
from moss_wardrobe_index import Scans
import moss_author_tones as study


def enabled(adapter,force=False,off=False):
    """Verify an optional profile before starting a new sampling job."""
    location=study.sibling(adapter)
    if off or (not force and not location.exists()):
        return False
    ensure(location.is_dir(),'Нет измерений авторских оттенков. Укажите --preserve-tones для предыдущего режима.')
    study.load(location,rules.portable(adapter))
    return True


def protected(job,row,i,marks,paper):
    """Previous changes, lettering, explicit hair and garment instructions always win."""
    root=child(job,row['fields'])/str(i)
    receipt=root/'guide.json'
    ensure(row['index']==i and digest(receipt)==row['guide_sha'],'Изменилась карта подсказок.')
    spec=read(receipt)
    ensure(spec['index']==i and spec['source']==row['source'],'Карта относится к другому рисунку.')
    label=pixels(checked(spec['mask'],root),'L')
    ensure(label.shape==marks.shape==paper.shape,'Разный размер контрольных масок.')
    veto=(paper>0)|(marks>0)|(label>=2)
    if row['policy']:
        place=child(job,row['controls'])/str(i)
        meta=place/'regions.json'
        ensure(digest(meta)==row['policy'],'Области цвета изменены.')
        receipt=read(meta)
        ensure(receipt['index']==i and receipt['input']==row['guide_sha'],'Изменилась связь с областью.')
        areas=pixels(checked(receipt['regions'],place),'L')
        ensure(areas.shape==veto.shape,'Области другого размера.')
        veto|=areas>0
    return veto


class Tones:
    def __init__(self,flow,adapter,table,ready,profile=None):
        self.config=None
        if not getattr(flow,'author_tones',False):
            return
        base=profile if profile is not None else study.sibling(adapter)
        ensure(base.is_dir(),'Для этого профиля нет проверенных измерений авторского цвета.')
        card=rules.portable(adapter)
        self.model,doc=study.load(base,card)
        self.key=doc['signature']
        self.job=flow.job
        self.table=table
        self.scans=Scans(flow.job/'fields')
        plan=read(self.scans.home/'plan.json')
        ensure(plan['model']==card['head'] and plan['features']==digest(study.ROOT/'tools/moss_cloth_encode.py'),
               'Несовместимая версия распознавания рисунка.')
        records=[]
        for i in sorted(ready):
            row=self.scans.rows[i]
            raw=ready[i]
            ensure(raw['index']==i and row==flow.rows[i]['scan'] and row['book']==flow.book and
                   raw['source']==table[i]['source'] and raw['source']['sha256']==row['sha256']
                   and row['sha256'] not in card['train'],'Чужой или учебный рисунок.')
            records.append(dict(index=i,guide=table[i]['guide_sha'],policy=table[i]['policy'],
                                field=digest(self.scans.home/f'{i:04d}.json')))
        self.config=dict(profile=entry(base/'profile.json'),source=self.scans.signature,inputs=records,
                         algorithm=tones.VERSION,worker=digest(Path(__file__)),
                         code=[digest(Path(m.__file__)) for m in
                               (tones,study,cloth_colour,moss_light,press_light,wardrobe)])

    def apply(self,i,gray,rgb,marks,paper):
        if not self.config:
            return rgb,marks,None
        ensure(np.array_equal(gray,self.scans.image(i)) and not (marks>=tones.MARK).any(),
               'Неверный исходник или повторная авторская поправка.')
        veto=protected(self.job,self.table[i],i,marks,paper)
        out,mask,stats=tones.apply(gray,rgb,*self.scans.field(i),veto,self.model)
        ensure(not (mask&veto).any() and np.array_equal(mask,np.any(out!=rgb,2)) and
               np.array_equal(moss_light.luma(rgb),moss_light.luma(out)),'Неверная граница поправки.')
        updated=marks.copy()
        updated[mask]=tones.MARK
        stats.update(signature=self.key,eligible=int((~veto).sum()))
        return out,updated,stats

    def verify(self,i,gray,raw,cached,marks,paper,note):
        """Reconstruct the last step. Its pixels were previously identical to the native RAW."""
        active=marks==tones.MARK
        ensure(not (marks>tones.MARK).any(),'Неизвестная отметка изменения цвета.')
        if not self.config:
            ensure(note is None and not active.any(),'Авторская поправка без профиля.')
            return cached,marks
        restore=cached.copy()
        restore[active]=raw[active]
        prior=marks.copy()
        prior[active]=0
        out,labels,data=self.apply(i,gray,restore,prior,paper)
        ensure(np.array_equal(out,cached) and np.array_equal(labels,marks)
               and note and fingerprint(data)==fingerprint(note),'Расходятся данные авторской поправки.')
        return restore,prior
