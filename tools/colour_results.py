"""Publish a local review of verified colour layers, with an optional panel substitution."""
import argparse
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from colour_trial import check, checked, read, save
from score_colour_trial import rgb, data as metrics
from mip import color_compare, moss_light
from mip.runtime import digest, local


def grid_check(row, decision):
    """Measure the same Native pixels before and after the archived grid. No inference."""
    gray = rgb(row['scan'])[:,:,0]
    old = row['variants']['moss']
    native = row['variants']['native']
    scan = np.repeat(gray[:,:,None],3,axis=2)
    raw, large = rgb(old['raw']), rgb(native['raw'])
    check(large.shape==scan.shape)
    size = raw.shape[1::-1]
    check(size[0]<=gray.shape[1] and size[1]<=gray.shape[0])
    def measure(value):
        score = metrics(gray,value,np.zeros_like(gray,dtype=bool),{})
        return {key:score[key] for key in ('match','strong','retained')}
    results = dict(archived=measure(raw),native=measure(large),
                   reduced=measure(cv2.resize(large,size,interpolation=cv2.INTER_AREA)),
                   scan_reduced=measure(cv2.resize(scan,size,interpolation=cv2.INTER_AREA)),
                   direct=measure(rgb(old['final'])),native_direct=measure(rgb(native['final'])))
    if 'file' in decision:
        results['controlled'] = measure(rgb(decision['file']))
    return dict(name=row['name'],raw_size=size,native_size=gray.shape[::-1],results=results)


def verify_selection(row, decision):
    """The proposed output must be an exact copy of one of two finals in each region."""
    check(row['name']==decision['name'] and decision['base']=='native')
    actual = rgb(decision['file'])
    primary = rgb(row['variants']['native']['final'])
    prior = rgb(row['variants']['moss']['final'])
    gray = rgb(row['scan'])[:,:,0]
    check(primary.shape==prior.shape==actual.shape and actual.shape[:2]==gray.shape)
    changed = np.any(primary!=actual,axis=2)
    check(int(changed.sum())==decision['changed']>0 and decision['outside']==0)
    mask = np.zeros_like(changed)
    areas = []
    for region in decision['regions']:
        if 'frame' not in region:
            continue
        x,y,r,b = region['frame']
        check(0<=x<r<=gray.shape[1] and 0<=y<b<=gray.shape[0])
        check(not mask[y:b,x:r].any() and np.array_equal(actual[y:b,x:r],prior[y:b,x:r]))
        mask[y:b,x:r] = True
        pixels = int(changed[y:b,x:r].sum())
        if pixels:
            areas.append(dict(rect=[x,y,r,b],center=[(x+r)//2,(y+b)//2],pixels=pixels))
    check(not np.any(changed & ~mask))
    total,kept = moss_light.line_check(gray,np.repeat(gray[:,:,None],3,axis=2),actual)
    check(total==kept)
    return areas


def add_page(gallery, labels, row, decision):
    x,y,r,b = row['rect']
    size = (r-x,b-y)
    images, names, notes, changes = {}, {}, [], []
    def add(key, title, art, raw=False):
        file = checked(art)
        with Image.open(file) as im:
            check(raw or im.size==size)
            if raw:
                title += f' · RAW {im.width}×{im.height}'
        images[key] = gallery.image(ROOT,file,art['sha256'])
        names[key] = title
    methods = row['variants']
    check(row['name']==decision['name'])
    native = 'native' in methods
    chosen = 'file' in decision
    add('scan','Исходник',row['scan'])
    if native:
        add('beforepress','MOSS · прежний Direct',methods['moss']['final'])
        add('raw','MOSS',methods['moss']['raw'],True)
        add('native_raw','Native',methods['native']['raw'],True)
        add('native_direct' if chosen else 'result','Native · Direct',methods['native']['final'])
        if chosen:
            areas = verify_selection(row,decision)
            add('result','Native · контроль панелей',decision['file'])
            changes.append(dict(start='native_direct',end='result',areas=areas))
            notes.append(f'Контроль вернул прежний Direct для выбранных панелей. Изменено {decision["changed"]:,} пикселей внутри рамок. За границами изменений нет.'.replace(',',' '))
            notes.append('Кнопка «Участок» показывает разницу между Native и вариантом с проверкой.')
        notes.append('Сравните также два RAW. Один масштаб просмотра позволяет найти сдвиги рисунка.')
    else:
        add('result','MOSS · Direct',methods['moss']['final'])
        add('raw','MOSS',methods['moss']['raw'],True)
    restored = []
    for key,info in methods.items():
        if key in ('moss','native'):
            continue
        title = labels[key]
        add(key+'_raw',title,info['raw'],True)
        if 'final' not in info:
            notes.append(title+' · Direct отклонён при проверке.')
            continue
        image = info['final']
        proof = checked(image).with_name('verified.json')
        if proof.is_file():
            receipt = read(proof)
            check(receipt['final']==image and receipt['inputs']['raw']==info['raw']['sha256']
                  and receipt['inputs']['scan']==row['scan']['sha256'])
            if receipt['checks']['recovery'].get('rollback'):
                restored.append(title)
        tag = 'beforepress' if not native and key=='panelpainter' else key+'_direct'
        add(tag,title+' · Direct',image)
    if restored:
        notes.append('Защита линий вернула исходную яркость у '+' и '.join(restored)+'.')
    if not row['whole']:
        notes.append('Фрагмент. Архивные модели видели целую страницу, новые получили только этот участок.')
    title = row['name']+(' · Native' if native else '' if row['whole'] else ' · фрагмент')
    gallery.pages.append(dict(title=title,section='Сравнение моделей',variants=images,mode=names['result'],
        warning=False,compact=False,notes=notes,changes=changes,panels=row['panels'],labels=names,
        width=size[0],height=size[1],stats=dict(panels=len(row['panels']))))


def publish(scores, review, dest, grid=None):
    check(dest.suffix.lower()=='.html' and not dest.exists())
    data, control = read(scores),read(review)
    check(control['scores']==digest(scores))
    gallery = color_compare.Gallery(ROOT)
    rows = zip(data['rows'],control['rows'],strict=True)
    for row,decision in sorted(rows,key=lambda pair:'native' not in pair[0]['variants']):
        add_page(gallery,data['labels'],row,decision)
    if grid:
        check(grid.suffix.lower()=='.json' and not grid.exists())
        pairs = zip(data['rows'],control['rows'],strict=True)
        measurements = [grid_check(r,d) for r,d in pairs if 'native' in r['variants']]
        save(grid,dict(scores=digest(scores),decision=digest(review),code=digest(Path(__file__)),
                       opencv=cv2.__version__,measurements=measurements))
    page = gallery.render(destination=dest,heading='MOSS Direct · проверка цвета',
        about=['Выберите две версии сверху. Кнопка 100% показывает размер скана. В названии RAW указан размер файла.',
               'Direct совмещает цвет с исходным рисунком. Контроль панелей пока экспериментальный.',
               'Галерея использует локальные файлы в Logs и Result. Для просмотра сохраните обе папки.'])
    with dest.open('xb') as f:
        f.write(page)
    print(len(gallery.pages),'cases,',len(gallery.assets),'verified images')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('scores',type=Path)
    cli.add_argument('review',type=Path)
    cli.add_argument('destination',type=Path)
    cli.add_argument('--grid',type=Path,help='Optional Native grid measurements, relative to Result')
    opts = cli.parse_args()
    publish(*(local(ROOT/'Result',p) for p in (opts.scores,opts.review,opts.destination)),
            grid=local(ROOT/'Result',opts.grid) if opts.grid else None)
