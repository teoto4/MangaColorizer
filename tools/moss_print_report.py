"""Create a local proof sheet for held-out colourization crops and a checked copy of an adapter."""
from pathlib import Path
import sys
import argparse
from urllib.parse import unquote
from uuid import uuid4
import shutil
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import digest,local
from mip.cloth_book import child,ensure
from moss_author_set import entry,checked,read,write
from moss_author_scores import verified,metrics,pixels
from moss_continuity_publish import pack
from moss_region_review import panel


def stages(job,lock,part,study):
    # Re-check all links before trusting saved scores, including the selected checkpoint.
    base=child(job/'render','base-'+part)
    branch=child(job/'render',lock['run']+'-'+part)
    report=child(branch,lock['correction'])
    card=read(report/'scores.json')
    setup=read(branch/'setup.json')
    control=read(base/'setup.json')
    ensure(control['data']==setup['data']==lock['verified']['sha256'] and
           setup['group']==control['group']==('validation' if part=='val' else 'test') and
           setup['proof']==lock['weights'] and setup['strength']==lock['strength'] and
           control['proof'] is None and control['indices']==setup['indices'] and
           card['renderer']==entry(branch/'setup.json') and card['version']==lock['method']
           and card['visual']['worker']==lock['feature']['sha256'] and
           [r['index']for r in card['outputs']]==setup['indices'],'Другая выборка или версия.')
    for row in card['outputs']:
        i=row['index']
        rec=study['pairs'][i]
        ensure(rec['group']==setup['group'],'Ошибка разделения книг.')
        scan=checked(rec['scan'],job/'pairs')
        ref=checked(rec['target'],job/'pairs')
        raw,a=verified(base,i,rec['scan'])
        tuned,b=verified(branch,i,rec['scan'])
        ensure(entry(tuned)==row['input'],'Изменена генерация до палитры.')
        files={'scan':scan,'raw':raw,'tuned':tuned,'final':checked(row['final'],report),'reference':ref}
        yield i,rec,files,dict(base=a,trial=b)


def freeze(job):
    """Pre-register the second adapter only if the validation gate passes, before looking at test."""
    root=job/'render'
    ensure(not any((root/name).exists()for name in ('base-test','chroma-test')),'Тест уже начат.')
    pilot=read(job/'training/chroma/selection.json')
    proof=pilot['winner']['proof']
    scored=read(root/'chroma-val/scores.json')['means']
    adjusted=read(root/'chroma-val/balanced/scores.json')['means']
    setup=read(root/'chroma-val/setup.json')
    ensure(not pilot['smoke'] and setup['proof']==proof and setup['strength']==1. and
           setup['group']=='validation' and setup['data']==digest(job/'set.json') and
           adjusted['ab_error']<scored['ab_error'][0] and adjusted['stroke_pct']>=scored['stroke_pct'][0]
           and abs(adjusted['stroke_pct']-scored['stroke_pct'][1])<.001 and
           adjusted['missed_pct']<min(15.,scored['missed_pct'][0]),'Контрольная проверка не пройдена.')
    records=[entry(root/d/'scores.json')for d in
             ('pilot-val','chroma-val','chroma-val/print','chroma-val/match','chroma-val/balanced')]
    doc=dict(verified=entry(job/'set.json'),candidates=records,
        method=entry(ROOT/'tools/moss_print_transfer.py'),feature=entry(ROOT/'tools/moss_print_features.py'),
        run='chroma',strength=1.0,weights=proof,correction='balanced',
        selected='Colour error below the baseline, no new loss of directed strokes, missed colour fraction below baseline and below 15 percent on validation. Do not select on the test book.')
    write(job/'locked-pilot.json',doc)


def publish(job,dest):
    lock=read(job/'locked-pilot.json')
    ensure(not dest.exists() and lock['run']=='chroma' and lock['correction']=='balanced','Неверный план проверки.')
    study=read(checked(lock['verified'],job))
    for file in [lock['feature'],lock['method']]+lock['candidates']:
        checked(file)
    home=child(job/'training',lock['run'])
    proof=read(home/'selection.json')
    ensure(not proof['smoke'] and proof['winner']['proof']==lock['weights'],'Не подтверждены веса.')
    adapter=child(home,lock['weights']['file'])
    ensure(digest(adapter)==lock['weights']['sha256'],'Изменена LoRA.')
    title={'scan':'Вход · серый','raw':'MOSS + MangaColorist','tuned':'С личной LoRA','final':'LoRA + палитра',
           'reference':'Цветная печать','first':'Первая LoRA'}
    sheets=[]
    results={}
    files=[]
    for part in ('test','val'):
        rows=[]
        stats=[]
        for i,rec,versions,receipts in stages(job,lock,part,study):
            pics={}
            gray=pixels(versions['scan'],'L')
            orig=pixels(versions['reference'],'RGB')
            if part=='val':
                versions['first']=verified(job/'render/pilot-val',i,rec['scan'])[0]
            measurements={}
            for key,source in versions.items():
                with Image.open(source)as im:
                    ensure(list(im.size)==study['shape'],'Сетка изменилась.')
                if key not in ('scan','reference'):
                    m=measurements[key]=metrics(gray,pixels(source,'RGB'),orig)
                    caption='Штрихи %.1f%% · ошибка a*b* %.2f · ΔE76 %.2f'%(m['stroke_pct'],m['ab_error'],m['de76'])
                else:
                    caption='Серый фрагмент цветной страницы' if key=='scan' else 'Оригинал для проверки'
                pics[key]=panel(dest,title[key],source,study['shape'],caption.replace('.',','))
                ensure((dest/unquote(pics[key]['path'])).resolve()==source,'Нерабочая ссылка.')
            x,y,w,h=rec['crop']
            label='Фрагмент '+Path(rec['source']['file']).stem
            note=(f'Окно {w} × {h}, отступ слева {x}, сверху {y}. '
                  'Для проверки использована обесцвеченная копия печати. Эффект весов виден при сравнении MOSS и «С личной LoRA». '
                  'Вариант «LoRA + палитра» дополнительно использует цвета других книг этого автора.')
            rows.append(dict(name=label,book='Отложенная книга' if part=='test' else 'Настройка',
                             kind='Проверка по цветному оригиналу',note=note,variants=pics))
            stats.append(measurements)
            files.append(dict(index=i,split=part,links={k:entry(v)for k,v in versions.items()},
                              measurements=measurements,receipts=receipts))
        results[part]={key:{m:round(float(np.mean([row[key][m]for row in stats])),4)
                         for m in ['ab_error','de76','chroma_error','output_chroma','truth_chroma',
                                   'stroke_pct','missed_pct','light_error']}for key in stats[0]}
        sheets.append(dict(name='Проверка' if part=='test' else 'Настройка',left='raw',pages=rows))
    temp=child(ROOT/'Result','.proof-'+uuid4().hex)
    temp.mkdir()
    with (temp/'Сравнить.html').open('x',encoding='utf-8')as f:
        f.write(pack(sheets))
    copy=temp/'MOSS-Print-Study.safetensors'
    with copy.open('xb') as f,adapter.open('rb') as original:
        shutil.copyfileobj(original,f)
    ensure(digest(copy)==lock['weights']['sha256'],'Не удалось скопировать веса.')
    write(temp/'evidence.json',dict(lock=entry(job/'locked-pilot.json'),source=entry(adapter),
        records=files,averages=results,html=digest(temp/'Сравнить.html'),program=entry(Path(__file__))))
    temp.rename(dest)
    print(dest,results['test'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('name',nargs='?')
    cli.add_argument('--freeze',action='store_true')
    args=cli.parse_args()
    job=local(ROOT/'Logs',args.job)
    if args.freeze:
        freeze(job)
    else:
        publish(job,child(ROOT/'Result',args.name))
