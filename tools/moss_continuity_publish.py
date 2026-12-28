"""Assemble a portable, offline comparison of verified MOSS renders. No generation or rescaling."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import quote
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import digest,local
from moss_author_set import entry,checked,read,write
from moss_author_scores import require,pixels,metrics,verified
from moss_continuity_report import guided,stored
from moss_context_compare import compare


TEMPLATE=Path(__file__).with_name('moss_continuity_gallery.html')
NAMES={'scan':'Скан','raw':'MOSS RAW','prior':'LoRA 01','model':'02 · до согласования',
       'final':'LoRA 02','truth':'Оригинал в цвете','pilot':'Эксперимент'}
DETAILS={'scan':'Монохромный вход','truth':'Авторский цвет · только для проверки',
         'model':'До уточнения палитры','prior':'Сохранённая версия 01'}


def pack(data):
    template=TEMPLATE.read_text('utf-8')
    require(template.count('/*DATA*/[]')==1)
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    return template.replace('/*DATA*/[]',payload.replace('<',r'\u003c').replace('>',r'\u003e'))


def child(base,key):
    require(isinstance(key,str) and key and key.strip()==key and
            not any(c in key for c in r'\/:*?"<>|') and not key.endswith('.'))
    target=local(base,Path(key))
    require(target.parent==base.resolve() and target.name==key)
    return target


def legacy(library,src):
    table=read(checked(read(library/'assembly.json')['pages'],library))
    matched=[r for r in table if r['source']==src and not r['colour']]
    require(len(matched)==1)
    return checked(matched[0]['layers']['raw'],ROOT/'Logs')


def balance(folder,index,src,scan,raw):
    mark=read(folder/str(index)/'balance.json')
    setup=folder/'setup.json'
    require(mark['index']==index and mark['setup']==digest(setup)
            and mark['raw']==entry(raw) and mark['scan']==entry(scan))
    rows=[row for row in read(setup)['inputs'] if row['index']==index]
    require(len(rows)==1 and rows[0]['source']==src and rows[0]['raw']==entry(raw)
            and rows[0]['scan']==entry(scan))
    result=checked(mark['output'],folder/str(index) if mark['changes'] else folder.parent)
    require(mark['changes'] or result==raw)
    return result


def refinement(folder,index,scan,raw,run,portrait):
    """Compare two revisions of the same accepted MOSS file. Reject unrelated RGBs."""
    spec=folder/'setup.json'
    config=read(spec)
    home=folder/str(index)
    mark=read(home/'ready.json')
    expected=entry(raw)
    require(mark['index']==index and mark['setup']==digest(spec) and mark['input']==expected
            and mark['scan']==entry(scan))
    if portrait:
        rows=[r for r in config['inputs'] if r['index']==index]
        require(config['trial']==entry(run/'setup.json') and len(rows)==1 and rows[0]['raw']==expected
                and rows[0]['scan']==mark['scan'] and rows[0]['receipt']==entry(raw.parent/'accepted.json'))
    else:
        require(config['generated']==digest(run/'setup.json'))
    changed=checked(mark['result'],home if mark['new'] else run)
    labels=checked(mark['labels'],home)
    require(changed==(home/'colour.png' if mark['new'] else raw))
    with Image.open(labels) as file:
        mask=np.asarray(file)>0
    before=pixels(raw,'RGB')
    after=pixels(changed,'RGB')
    require(before.shape==after.shape and before.shape[:2]==mask.shape)
    difference=np.any(before!=after,axis=2)
    require(not (difference&~mask).any() and int(difference.sum())==mark['notes']['pixels']
            and bool(difference.any())==mark['new'] and (not portrait or np.array_equal(difference,mask)))
    return changed,digest(home/'ready.json')


def last_pass(folder,index,scan,raw,job,role,trial):
    """Verify every declared edit against its actual preceding RGB and source, not a filename."""
    spec=folder/'setup.json'
    config=read(spec)
    home=folder/str(index)
    mark=read(home/'ready.json')
    expected=entry(raw)
    require(mark['index']==index and mark['setup']==digest(spec) and mark['input']==expected
            and mark['scan']==entry(scan))
    if role=='inset':
        require(config['schema']=='moss-cover-inset-1' and config['trial']==entry(trial/'setup.json'))
        checked(mark['fields'],job)
        checked(mark['tests'],home)
        amount=sum(row['pixels'] for row in mark['notes'])
    else:
        require(role=='lettering' and config['version']=='moss-letter-1')
        plan=read(checked(config['plan'],job))
        require([v for v in plan['pages'] if v['index']==index]==[
                  dict(index=index,scan=entry(scan),input=expected)])
        amount=mark['notes']['pixels']
        require(not any(r['before'] and not r['after'] for r in mark['notes']['audit']))
    changed=checked(mark['result'],home if mark['new'] else job)
    require(changed==(home/'colour.png' if mark['new'] else raw))
    labels=checked(mark['labels'],home)
    with Image.open(labels) as file:
        mask=np.asarray(file)>0
    before=pixels(raw,'RGB')
    after=pixels(changed,'RGB')
    require(before.shape==after.shape and before.shape[:2]==mask.shape and
            np.array_equal(np.any(before!=after,axis=2),mask) and
            int(mask.sum())==amount and bool(amount)==mark['new'])
    if role=='lettering':
        require(np.all(after[mask]==pixels(scan,'L')[mask,None]))
    elif amount:
        levels=[cv2.cvtColor(a[mask][None].astype('f')/255,cv2.COLOR_RGB2LAB)[0,:,0] for a in (before,after)]
        require(np.max(np.abs(levels[0]-levels[1]))<=.541)
    return changed,digest(home/'ready.json')


def page(job,archive,item,library):
    idx=item['index']
    run=child(job,item['run'])
    final,meta,gray,guide,native=guided(job,run,idx)
    src=guide['source']
    path=checked(src,ROOT/'input')
    previous=stored(archive,guide,native)
    versions={'scan':gray}
    if 'raw' in previous:
        versions['raw']=previous['raw']
    elif library and item.get('legacy'):
        versions['raw']=legacy(library,src)
        with Image.open(versions['raw']) as im:
            require(im.size!=tuple(native['size']))
    if 'adapter' in previous:
        versions['prior']=previous['adapter']
    if item.get('balance'):
        raw=final
        final=balance(child(job,item['balance']),idx,src,gray,raw)
        if final!=raw:
            versions['model']=raw
    versions['final']=final
    proof=dict(source=src['sha256'],render=meta['setup'],receipt=meta['native'],
               adapter=read(run/'setup.json')['proof']['sha256'],index=idx,
               elapsed=meta['elapsed'],peak=meta['peak'])
    if item.get('balance'):
        proof['balance']=digest(child(job,item['balance'])/str(idx)/'balance.json')
    if item.get('hair'):
        require(not item.get('balance'))
        versions['model']=final
        versions['final'],proof['hair']=refinement(child(job,item['hair']),idx,gray,final,run,True)
    if item.get('inset'):
        require(not item.get('balance') and not item.get('hair'))
        versions['model']=final
        versions['final'],proof['inset']=last_pass(
            child(job,item['inset']),idx,gray,final,job,'inset',run)
    if item.get('previous'):
        candidate=child(job,item['previous'])
        other,note,scanned,old,proof_old=guided(job,candidate,idx)
        require(note['source']==meta['source'] and old['source']==src and entry(scanned)==entry(gray)
                and proof_old['receipt']['seed']==native['receipt']['seed']
                and read(candidate/'setup.json')['proof']['sha256']==proof['adapter'])
        if item.get('previous_balance'):
            other=balance(child(job,item['previous_balance']),idx,src,scanned,other)
        versions['pilot']=other
        proof['previous']=note['native']
    if item.get('lettering'):
        versions['final'],proof['lettering']=last_pass(
            child(job,item['lettering']),idx,gray,versions['final'],job,'lettering',run)
    versions['final']=versions.pop('final')
    return path.parent.name,path.stem,versions,proof


def controls(job,archive,item):
    run=child(job/'render',item['run'])
    ref=child(archive/'render',item['reference'])
    pairs=read(job/'set.json')['pairs']
    before=read(archive/'set.json')['pairs']
    earlier=compare(job,run,archive,ref)
    for row in earlier['details']:
        i,j=row['index'],row['old_index']
        if item.get('select') and i not in item['select']:
            continue
        pair=pairs[i]
        proof=dict(source=pair['source']['sha256'],render=earlier['experiment'],
                   previous=earlier['earlier'],index=i,mode=pair['mode'],crop=pair['crop'],
                   adapter=read(run/'setup.json')['proof']['sha256'])
        name=checked(pair['source'],ROOT/'input').stem
        versions={'scan':checked(pair['scan'],job),'prior':verified(ref,j,before[j]['scan'])[0],
                  'final':verified(run,i,pair['scan'])[0],'truth':checked(pair['target'],job)}
        if item.get('objects'):
            model=versions.pop('final')
            truth=versions.pop('truth')
            result,proof['objects']=refinement(child(job,item['objects']),i,versions['scan'],model,run,False)
            versions.update(model=model,final=result,truth=truth)
        name+=' · '+('растр' if pair['mode']=='screen' else 'серый')
        yield name,versions,proof,item['notes'][str(i)]


def copy(path,out,relative):
    dest=local(out,relative)
    dest.parent.mkdir(parents=True,exist_ok=True)
    fingerprint=digest(path)
    with path.open('rb') as r,dest.open('xb') as w:
        shutil.copyfileobj(r,w)
    require(digest(dest)==fingerprint)
    return dict(path=quote(relative.as_posix()),sha256=fingerprint)


def publish(out,serial,book,name,files,proof,kind,note):
    require(set(files)>={'scan','final'} and isinstance(note,str) and len(note.strip())>0)
    gray=pixels(files['scan'],'L')
    truth=pixels(files['truth'],'RGB') if 'truth' in files else None
    h,w=gray.shape
    listing={}
    for key,source in files.items():
        with Image.open(source) as im:
            require(im.format=='PNG')
            width,height=im.size
        comparable=(width,height)==(w,h)
        require(key=='raw' or comparable)
        stem=NAMES[key]
        caption=DETAILS.get(key,'Родное разрешение')
        if key=='pilot' and 'previous' in proof:
            stem='02 · до проверки позы'
        result=None
        if key=='final' and 'model' in files:
            stem='02 · согласовано'
        if key=='final' and 'objects' in proof:
            stem='02 · с контекстом'
        if key=='final' and 'hair' in proof:
            stem='02 · память волос' if files['model']!=source else '02 · без изменений'
        if key=='final' and ('inset' in proof or 'lettering' in proof):
            stem='02 · итог'
        if key=='model' and 'inset' in proof:
            stem='02 · до уточнения портрета'
        if not comparable:
            stem+=' · архив'
            caption='Другой размер · только визуально'
        elif key not in ('scan','truth'):
            result=metrics(gray,pixels(source,'RGB'),truth)
            if truth is not None:
                caption='Ошибка цвета a*b* '+format(result['ab_error'],'.2f')
            else:
                caption='Контраст штрихов '+format(result['stroke_pct'],'.1f')+'%'
        relative=(Path('Готовые')/book/(name+'.png') if key=='final' and truth is None else
                  Path('Сравнение')/f'{serial:03d}'/(key+'.png'))
        listing[key]=dict(name=stem,size=[width,height],caption=f'{width} × {height}   ·   '+caption,
                          quality=result,**copy(source,out,relative))
    return dict(name=name,book=book,kind=kind,note=note,proof=proof,variants=listing)


def assemble(job,spec,dest):
    archive=child(ROOT/'Logs',spec['archive'])
    library=local(ROOT/'Logs',Path(spec['library'])) if spec.get('library') else None
    require(not dest.exists())
    tmp=child(dest.parent,'.working-'+uuid4().hex)
    tmp.mkdir()
    data=[]
    serial=0
    for group in spec['groups']:
        rows=[]
        for item in group['pages']:
            book,name,files,proof=page(job,archive,item,library)
            serial+=1
            rows.append(publish(tmp,serial,book,name,files,proof,group['kind'],item['note']))
            print(book,name,list(files),flush=True)
        require(rows)
        require(group.get('left','raw') in NAMES)
        data.append(dict(name=group['name'],pages=rows,left=group.get('left','raw')))
    for group in spec.get('controls',[]):
        rows=[]
        for name,files,proof,note in controls(child(ROOT/'Logs',group['job']),archive,group):
            serial+=1
            rows.append(publish(tmp,serial,group['book'],name,files,proof,group['kind'],note))
        require(rows)
        data.append(dict(name=group['name'],pages=rows,left='model' if group.get('objects') else 'prior'))
    require(data and all(r['proof']['adapter']==spec['adapter'] for g in data for r in g['pages']))
    write(tmp/'evidence.json',dict(schema='moss-comparison-2',data=data,code=digest(Path(__file__)),
                                  template=digest(TEMPLATE)))
    with (tmp/'Сравнить.html').open('x',encoding='utf-8') as f:
        f.write(pack(data))
    require(not dest.exists())
    tmp.rename(dest)
    print('Verified',serial,'cases in',dest.name)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job')
    parser.add_argument('spec')
    parser.add_argument('result')
    args=parser.parse_args()
    cv2.setNumThreads(3)
    job=child(ROOT/'Logs',args.job)
    assemble(job,read(child(job,args.spec)),child(ROOT/'Result',args.result))
