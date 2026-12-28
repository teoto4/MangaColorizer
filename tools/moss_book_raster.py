"""Independent, reversible colour sideband checks on registered native book outputs."""
from pathlib import Path
from uuid import uuid4
import argparse
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
from mip import cloth_raster as ra,cloth_tones,cloth_colour,moss_light,press_light
from mip.runtime import digest,fingerprint,local
from mip.cloth_book import child,ensure
from moss_author_set import entry,read,write,checked
from moss_author_scores import pixels
from moss_book_flow import Pause,lock
from moss_book_tones import protected
import moss_book_paper as balloons


def refine(flow,table,ready,pages,context):
    """Call only after verified palette assembly and before final OCR. Never use a print as chroma input."""
    flow.raster_notes={}
    job=flow.job
    root=local(job,context)
    setup=read(root/'setup.json')
    result=pages.copy()
    for i,source in pages.items():
        if flow.poll():
            raise Pause()
        state=root/str(i)
        record=read(state/'ready.json')
        ensure(record['result']==source and record['record']==ready[i] and ready[i] in setup['records']
               and ready[i]['source']==table[i]['source'],'Другая страница при проверке растра.')
        g=pixels(checked(ready[i]['scan'],job),'L')
        prior=pixels(checked(source,job),'RGB')
        ensure(prior.shape==g.shape+(3,),'У результата другой размер.')
        if g.size>4200000 or not ra.detect(g,prior):
            continue
        history=pixels(checked(record['changes'],state),'L')
        # A soft colour projection can contain the same periodic artefact. All structural edits are locked.
        paper,_,receipt=balloons.assess(job,ready[i]['scan'],g,balloons.recipe(),flow.poll)
        veto=protected(job,table[i],i,((history>0)&(history!=cloth_tones.MARK)).astype('u1'),paper)
        out,mask,note=ra.apply(g,prior,veto)
        if not note['pixels']:
            continue
        ensure(not (mask&veto).any() and np.array_equal(mask,np.any(out!=prior,axis=2))
               and np.array_equal(moss_light.luma(prior),moss_light.luma(out)),'Нарушена защита рисунка.')
        proof=dict(record=entry(state/'ready.json'),input=source,receipt=receipt,worker=digest(Path(__file__)),
                   algorithm=[digest(Path(m.__file__)) for m in (ra,cloth_colour,cloth_tones,moss_light,press_light)],
                   index=i,scan=ready[i]['scan'])
        dest=child(job,'raster-'+fingerprint(proof)[:22])
        if not dest.exists():
            temp=child(job,'.partial-'+uuid4().hex)
            temp.mkdir()
            image=balloons.save(temp,dest,'colour.png',out)
            marked=balloons.save(temp,dest,'support.png',np.uint8(mask)*255)
            write(temp/'ready.json',dict(proof=proof,notes=note,mask=marked,result=image))
            ensure(not dest.exists(),'Параллельная запись проверки растра.')
            temp.rename(dest)
        known=read(dest/'ready.json')
        ensure(known['proof']==proof and known['notes']==note and
               np.array_equal(pixels(checked(known['result'],dest),'RGB'),out) and
               np.array_equal(pixels(checked(known['mask'],dest),'L'),np.uint8(mask)*255),
               'Не воспроизводится результат проверки растра.')
        flow.raster_notes[i]=dict(pixels=note['pixels'],carrier=note['carrier'],
                                  receipt=entry(dest/'ready.json'),source=source)
        result[i]=known['result']
    return result


def controls(report):
    """Recheck the frozen full-print outputs without recomputing inference or palette."""
    import moss_print_control as experiment
    from moss_author_scores import metrics
    from moss_complexion_review import edges
    flow,table,ready=experiment.trial()
    data=read(report/'report.json')
    ensure(checked(data['recipe']['selection'],flow.job)==flow.job/'book.json','Другой набор отпечатков.')
    rows=data['pages']
    ensure(len(rows)==len(ready) and all(ready[i]['raw']==r['raw'] and ready[i]['source']==r['source']
           for i,r in enumerate(rows)),'Другой контрольный набор.')
    pages={i:r['after']for i,r in enumerate(rows)}
    roots={checked(path,flow.job).parent.parent for path in pages.values() if
           checked(path,flow.job).parent.parent.name.startswith('context-')}
    ensure(len(roots)==1,'В отчёте несколько наборов поправок.')
    context=roots.pop()
    with lock(flow.job):
        proposed=refine(flow,table,ready,pages,context)
        second=refine(flow,table,ready,pages,context)
        ensure(proposed==second,'Нестабильная проверка растра.')
        for i,r in proposed.items():
            if r==pages[i]:
                print(rows[i]['name'],'unchanged')
                continue
            before,after=[pixels(checked(p,flow.job),'RGB')for p in (pages[i],r)]
            original=checked(ready[i]['source'],ROOT/'input')
            with Image.open(original) as src:
                truth=np.asarray(src.convert('RGB'))
            gray=pixels(checked(ready[i]['scan'],flow.job),'L')
            print(rows[i]['name'],flow.raster_notes[i],edges(before,after))
            print([metrics(gray,variant,truth)['ab_error']for variant in (before,after)])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('report',type=Path)
    controls(local(ROOT/'Logs',cli.parse_args().report))
