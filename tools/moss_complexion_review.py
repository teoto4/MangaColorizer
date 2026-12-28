"""Audit an author colour curve on stored chapter PNGs and guided controls. No sampler or VAE."""
import argparse
from pathlib import Path
import sys
from urllib.parse import unquote
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
import cv2
from mip.runtime import local,digest
from mip import cloth_complexion as pigment,cloth_memory as cm,cloth_contracts
from moss_author_set import checked,read,write
from moss_author_scores import pixels,lab,require,verified
from moss_continuity_report import guided
from moss_continuity_publish import child,pack,publish,page,TEMPLATE
from moss_book_reuse import locate
from moss_wardrobe_index import Owners,Scans
from moss_control_faces import Controls,ControlFaces
from moss_appearance_plan import query
from moss_adapter_compare import local_colour
from moss_book_complexion import guards
import moss_author_complexion as learn
import moss_hair_balance as hb


def edges(rgb,after):
    """Count newly sharp chroma steps in previously smooth horizontal/vertical neighbouring pairs."""
    a,b=lab(rgb),lab(after)
    total=0
    for axis in (0,1):
        m=np.diff(a,axis=axis)
        n=np.diff(b,axis=axis)
        flat=(np.abs(m[...,0])<1.6)&(np.hypot(m[...,1],m[...,2])<1.1)
        total+=int((flat&(np.hypot(n[...,1],n[...,2])>2.1)).sum())
    return total


def save(folder,out,mask):
    folder.mkdir(exist_ok=False)
    for name,pic in [('changes.png',np.uint8(mask)*255),('colour.png',out)]:
        with (folder/name).open('xb') as f:
            Image.fromarray(pic).save(f,format='PNG',compress_level=3)
    return folder/'colour.png'


def fresh_entry(tmp,trial,left,name,book,serial,files,proof,gray,grid,owner,exclude,curve):
    before=pixels(files['final'],'RGB')
    result,mask,stats=pigment.apply(gray,before,grid,exclude,curve,owner)
    require(not (mask&exclude).any() and np.array_equal(mask,np.any(result!=before,axis=2)))
    stats['flat_pairs']=edges(before,result)
    new=save(trial/str(serial),result,mask)
    proof=dict(index=proof['index'],source=proof['source'],adapter=proof['adapter'],original=proof,
               correction=stats,before=digest(files['final']),after=digest(new),
               mask=digest(new.with_name('changes.png')))
    data={key:value for key,value in files.items() if key in ('scan','raw')}
    data.update(prior=files['final'],final=new)
    suffix='Изменено '+format(stats['pixels'],',').replace(',',' ')+' пикселей.'
    if 'truth' in files:
        data['truth']=files['truth']
        original=lab(pixels(files['truth'],'RGB'))
        predicted,_=cm.choose(cv2.resize(grid,gray.shape[::-1]),.22)
        area=(predicted==1)&(gray>36)
        stats['predicted_skin']=[local_colour(original,lab(im),area)for im in (before,result)]
        subtitle='Контроль с известным цветом'
        note='Вход получен из авторской страницы. Нажмите «Издание» для сверки. Метрики вычислены по всему фрагменту. '
    else:
        subtitle='Проверка по сохранённой странице'
        note='Сохранённый итог 02.1 и дополнительная коррекция оттенков. Ранний RAW не пересчитывался. '
    if stats['pixels']==0:
        note+='Недостаточно оснований для изменения. '
    record=publish(tmp,serial,book,name,data,proof,subtitle,note+suffix)
    record['variants']['prior']['name']=left
    record['variants']['final']['name']='02 · оттенки автора'
    if 'truth' in data:
        record['variants']['truth']['name']='Издание'
    return record


def archive(job,spec,album,scans,people,fields,curve,trial,tmp,serial):
    root=child(ROOT/'Logs',spec['archive'])
    donor=local(ROOT/'Logs',Path(spec['library'])) if spec.get('library') else None
    content=read(album/'evidence.json')
    require(content['schema']=='moss-comparison-2' and spec['adapter']==curve['adapter'])
    indexed={r['proof']['index']:r for g in content['data']for r in g['pages']}
    groups=[]
    for group in spec['groups']:
        records=[]
        for item in group['pages']:
            book,name,files,proof=page(job,root,item,donor)
            i=proof['index']
            record=indexed[i]
            require(record['proof']==proof and record['name']==name and record['book']==book and
                    proof['adapter']==curve['adapter'] and proof['source']==scans.rows[i]['sha256'])
            sealed=record['variants']['final']
            require(sealed['sha256']==digest(files['final'])==
                    digest(local(album,Path(unquote(sealed['path'])))))
            render=child(job,item['run'])
            raw,mark,scan,guide,_=guided(job,render,i)
            require(scan==files['scan'])
            gray=pixels(scan,'L')
            require(np.array_equal(gray,scans.image(i)))
            guide_mask=pixels(checked(guide['mask'],job),'L')
            regions=np.zeros_like(gray)
            if mark.get('constraint'):
                plan=read(render/'setup.json')
                loc=locate(job,plan['regions'],i,'regions.json',mark['constraint'])/str(i)
                regions=pixels(checked(read(loc/'regions.json')['regions'],loc),'L')
            meta,owner,_=people.load(i)
            parses=hb.evidence(fields,i,digest(fields/'setup.json'),meta['heads'])
            changed=np.any(pixels(raw,'RGB')!=pixels(files['final'],'RGB'),axis=2)
            exclude=guards(gray,guide_mask,regions,parses,np.zeros_like(gray),changed)
            serial+=1
            records.append(fresh_entry(tmp,trial,'02.1 · сохранено',name,book,serial,files,proof,
                                       gray,scans.field(i)[1],owner,exclude,curve['profile']))
            print(book,name,records[-1]['proof']['correction']['pixels'],flush=True)
        groups.append(dict(name=group['name'],pages=records,left='prior'))
    return serial,groups


def controls(stage,ref,trial,tmp,curve,serial):
    src=Controls(stage)
    faces=ControlFaces(src,child(stage,ref['faces']))
    indices=child(stage,ref['fields'])
    guides=child(stage,ref['guides'])
    heads=child(stage,ref['heads'])
    require(src.signature==curve['source'] and read(guides/'setup.json')['study']==src.signature and
            read(indices/'setup.json')['profile']==curve['head'])
    rows=[]
    for key in ref['renders']:
        base=child(stage/'render',key)
        plan=read(base/'setup.json')
        require(plan['group'] in ('validation','test') and plan['data']==src.signature and
                plan['guide']==digest(guides/'setup.json') and plan['proof']['sha256']==curve['adapter'])
        for i in plan['indices']:
            r=src.rows[i]
            require(r['group']==plan['group'] and r['source'] in src.study['split'][r['group']] and
                    r['source']['sha256'] not in {p['sha256']for p in src.study['split']['train']})
            original=checked(r['source'],ROOT/'input')
            gray,meta,identity,owner,tokens,grid=query(src,faces,indices,i)
            baseline,mark=verified(base,i,r['scan'])
            guide=guides/str(i)/'guide.json'
            require(mark['guide']==digest(guide))
            data=read(guide)
            label=pixels(checked(data['registered'],guide.parent),'L')
            exclude=np.isin(label,[c['key']for c in data['colours']if c['material']!='skin'])
            parses=hb.evidence(heads,i,digest(heads/'setup.json'),meta['heads'])
            exclude|=pigment.details(gray.shape,parses)
            files=dict(scan=checked(r['scan'],stage),final=baseline,truth=checked(r['target'],stage))
            proof=dict(source=r['source']['sha256'],index=i,adapter=curve['adapter'],render=mark['setup'],
                       group=r['group'],scan=r['scan']['sha256'],guide=mark['guide'])
            serial+=1
            name=original.stem+' · '+str(i)
            record=fresh_entry(tmp,trial,'02 · RAW',name,'Контроль',serial,files,proof,gray,
                               grid,owner,exclude,curve['profile'])
            rows.append(record)
            print(name,record['proof']['correction']['pixels'],flush=True)
    return dict(name='Цвет автора',pages=rows,left='prior')


def audit(path):
    proof=read(path/'evidence.json')
    require(proof['schema']=='moss-complexion-audit-1')
    require(pack(proof['data'])==(path/'Сравнить.html').read_text('utf-8'))
    count=0
    for group in proof['data']:
        for row in group['pages']:
            versions=row['variants']
            for name,pic in versions.items():
                target=local(path,Path(unquote(pic['path'])))
                require(digest(target)==pic['sha256'])
                with Image.open(target) as im:
                    require(im.format=='PNG' and list(im.size)==pic['size'])
                    if name!='raw':
                        require(pic['size']==versions['scan']['size'])
                count+=1
            require(versions['final']['sha256']==row['proof']['after'] and
                    versions['prior']['sha256']==row['proof']['before'])
    return count


def main(job,config,folder,dest):
    require(not dest.exists() and not folder.exists())
    cv2.setNumThreads(3)
    folder.mkdir()
    temp=child(dest.parent,'.working-'+uuid4().hex)
    temp.mkdir()
    archive_dir=child(ROOT/'Result',config['album'])
    spec=read(child(job,config['spec']))
    adapter=child(ROOT/'models/moss-author',config['adapter'])
    card=cloth_contracts.portable(adapter)
    curve=read(learn.sibling(adapter))
    learn.verify(curve,card)
    scans=Scans(child(job,config['maps']))
    require(read(scans.home/'plan.json')['model']==card['head'])
    people=Owners(scans,child(job,config['owners']))
    fields=child(job,config['heads'])
    n,groups=archive(job,spec,archive_dir,scans,people,fields,curve,folder,temp,0)
    if 'controls' in config:
        ref=config['controls']
        groups.append(controls(child(ROOT/'Logs',ref['study']),ref,folder,temp,curve,n))
    info=dict(schema='moss-complexion-audit-1',data=groups,script=digest(Path(__file__)),
              curve=curve['signature'],model=digest(Path(pigment.__file__)),config=config,
              template=digest(TEMPLATE),source=digest(archive_dir/'evidence.json'))
    write(temp/'evidence.json',info)
    with (temp/'Сравнить.html').open('x',encoding='utf-8') as stream:
        stream.write(pack(groups))
    count=audit(temp)
    require(not dest.exists())
    temp.rename(dest)
    print('Verified',count,dest)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('job','plan','review','album'):
        cli.add_argument(name)
    args=cli.parse_args()
    base=child(ROOT/'Logs',args.job)
    main(base,read(child(base,args.plan)),child(base,args.review),child(ROOT/'Result',args.album))
