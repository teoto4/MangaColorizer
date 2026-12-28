"""Read-only observations of original prints and verified native MOSS renders."""
from pathlib import Path
import numpy as np
from mip import cloth_ornaments as motif,cloth_memory as memory
from mip.cloth_book import ensure
from mip.runtime import digest,fingerprint
from moss_author_set import checked
from moss_author_scores import pixels
from moss_book_flow import Pause
from moss_wardrobe_index import Scans


class Ornaments:
    def __init__(self,flow,ready):
        self.cases={}
        self.config=None
        self.shiny=not getattr(flow,'flat_ornaments',False)
        if len(ready)<3 or getattr(flow,'preserve_ornaments',False):
            return
        scans=Scans(flow.job/'fields')
        records=[]
        seals=[]
        for i in sorted(ready):
            if flow.poll():
                raise Pause()
            row=scans.rows[i]
            rec=ready[i]
            ensure(row==flow.rows[i]['scan'] and row['book']==flow.book and
                   rec['index']==i and rec['source']['sha256']==row['sha256'],'Деталь от другой страницы.')
            neighbours={scans.rows[j]['sha256'] for j in ready if j!=i and memory.related(row,scans.rows[j])}
            if len(neighbours)<2:
                continue
            gray=pixels(checked(rec['scan'],flow.job),'L')
            shapes=list(motif.ridges(gray))
            if not shapes:
                continue
            ensure(np.array_equal(scans.image(i),gray),'Другой оригинал для мелкой детали.')
            tokens,_=scans.field(i)
            raw=pixels(checked(rec['raw'],flow.job),'RGB')
            records.extend(motif.extract(i,row,gray,raw,tokens,shapes))
            seals.append(dict(index=i,field=digest(scans.home/f'{i:04d}.json')))
        self.cases=motif.plan(records)
        self.config=dict(schema=motif.VERSION,source=scans.signature,entries=seals,shiny=self.shiny,
                         logic=digest(Path(motif.__file__)),relation=digest(Path(memory.__file__)),
                         worker=digest(Path(__file__)))

    def apply(self,i,rgb,change,paper):
        if i not in self.cases:
            return rgb,change,None
        image,mask,rows=motif.apply(rgb,change,paper,self.cases[i],self.shiny)
        if not rows:
            return rgb,change,None
        n=sum(r['pixels'] for r in rows)
        ensure(n==int((mask==motif.MARK).sum()) and not np.any((mask==motif.MARK)&(paper>0)),
               'Изменена чужая область при переносе детали.')
        return image,mask,dict(version=motif.VERSION,pixels=n,items=rows)

    def verify(self,i,raw,cached,change,note,paper):
        """Reconstruct only the claimed step. Other decisions and ink masks stay untouched."""
        marked=change==motif.MARK
        if i not in self.cases:
            ensure(note is None and not np.any(marked),'Нет опоры для цвета детали.')
            return
        clean=cached.copy()
        clean[marked]=raw[marked]
        base=change.copy()
        base[marked]=0
        image,mask,proof=self.apply(i,clean,base,paper)
        ensure(np.array_equal(cached,image) and np.array_equal(change,mask) and
               fingerprint(dict(record=proof))==fingerprint(dict(record=note)),
               'Изменилось обоснование переноса цвета детали.')
