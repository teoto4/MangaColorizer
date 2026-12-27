"""Replay a local Direct comparison from signed 1.9 layers. No generation or networking.

Run with a JSON manifest under Logs and a new directory under Result.
Each entry names a prior 'record' under Logs. Specify either a verified 'direct'
record, or 'rect' [left, top, right, bottom] for a region-only CPU test.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'engine'))

import layout
import paint
import registration
from mip import color_compare, moss_color, moss_direct, moss_light as ml
from mip.runtime import digest, local


def require(value):
    if not value:
        raise ValueError('Не совпали данные контрольного прогона')


def array(path):
    with Image.open(path) as im:
        return np.array(im.convert('RGB'))


def crop(image, rect):
    x, y, r, b = rect
    return image[y:b, x:r].copy()


def compare(gray, img, donor, lock):
    """Distance to the given donor, not semantic accuracy or artistic merit."""
    y, v = ml.luma(img), ml.luma(donor)
    light = np.abs(cv2.GaussianBlur(y,(0,0),3) - cv2.GaussianBlur(v,(0,0),3))
    colour = np.abs((img-y[...,None])-(donor-v[...,None])).mean(2)
    mask = (gray > 32) & ~lock & (np.ptp(donor,2) > 12)
    protected = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    total, kept = ml.line_check(gray, protected, img)
    require(mask.any())
    return dict(pixels=int(mask.sum()), light=float(light[mask].mean()),
                chroma=float(colour[mask].mean()), stroke_sites=total, retained=kept,
                match=registration.match_score(gray,img))


def test_draft(gray, direct, draft, lock, raw):
    """A controlled alternative. Only fill weakly coloured surfaces using the old FLUX draft."""
    active = (gray > 55) & ~lock & (np.ptp(raw,2) < 20) & (np.ptp(draft,2) > 30)
    y = ml.luma(direct)
    tint = direct.astype('f') - y[...,None]
    other = draft.astype('f') - ml.luma(draft)[...,None]
    amount = .35 * cv2.GaussianBlur(active.astype('f'),(0,0),2)
    out = ml.gamut_map(y,tint+(other-tint)*amount[...,None])
    out[lock | (gray <= 55) | (amount < .001)] = direct[lock | (gray <= 55) | (amount < .001)]
    return out, int(active.sum())


def one(gallery, folder, item, idx):
    start = time.perf_counter()
    d = local(ROOT/'Logs', Path(item['record']))
    j = json.loads((d/'run.json').read_bytes())
    m = d/'color-engine/moss'
    source = local(ROOT/'input', Path(j['source']))
    final = local(ROOT/'Result', Path(j['output']))
    draft = local(d, Path(j['draft']))
    base = j['color_pass']
    weights = moss_color.signature(ROOT)
    require(base['version']=='moss-plus-1.9' and j['personal_guidance'] is False
            and j['source_hash']==digest(source) and digest(final)==j['output_hash']
            and j['draft_hash']==digest(draft) and digest(m/'report.json')==base['moss']['report_sha256']
            and base['moss']['weights']==weights)
    raw, receipt = moss_color.load_raw(m, weights, digest(m/'scan.png'))
    require(receipt == base['moss']['draft'])
    g = paint.read(source)
    require(np.array_equal(g, paint.read(m/'scan.png')))
    h,w = g.shape
    rect = item.get('rect', [0,0,w,h])
    x,y,r,b = rect
    require(0<=x<r<=w and 0<=y<b<=h and (('rect' in item) != ('direct' in item)))
    raw = crop(raw,[round(x*raw.shape[1]/w),round(y*raw.shape[0]/h),
                    round(r*raw.shape[1]/w),round(b*raw.shape[0]/h)])
    gray = crop(g,rect)
    old, flux = crop(array(final),rect), crop(array(draft),rect)
    lock,_ = moss_direct.paper(gray, layout.layout(gray), ROOT, lambda:False)
    assets = {}
    local_dir = folder / f'{idx:02d}'
    local_dir.mkdir()
    def save(name, value):
        file = local_dir / (name+'.png')
        Image.fromarray(value).save(file)
        assets[name] = file
    if 'direct' in item:
        current = local(ROOT/'Logs', Path(item['direct']))
        job = json.loads((current/'run.json').read_bytes())
        key = job['color_pass']['moss']
        assets.update(scan=source, raw=m/'raw.png', legacy=draft, beforepress=final,
                      aligned=current/'color-engine/moss/aligned.png',
                      result=local(ROOT/'Result',Path(job['output'])))
        require(job['color_pass']['mode']=='moss_direct' and key['draft']==receipt and key['reused']
                and job['source_hash']==j['source_hash'] and key['code']==digest(Path(moss_direct.__file__))
                and digest(assets['result'])==job['output_hash']
                and digest(assets['aligned'])==key['aligned_sha256']
                and digest(current/'color-engine/moss/report.json')==key['report_sha256'])
        result, aligned = array(assets['result']), array(assets['aligned'])
        panels = job['color_panels']
        seconds = job['seconds']
    else:
        panels = [dict(id=str(n),rect=box) for n,box in enumerate(layout.layout(gray)[0])]
        layer = []
        result,key = moss_direct.render(gray,raw,lock,panels,save_aligned=layer.append)
        seconds = time.perf_counter()-start
        aligned = layer[0]
        for name,value in [('scan',gray),('legacy',flux),('raw',raw),('beforepress',old),
                           ('aligned',aligned),('result',result)]:
            save(name,value)
    require(gray.shape==aligned.shape[:2]==old.shape[:2]==result.shape[:2]==flux.shape[:2])
    alternative, count = test_draft(gray,result,flux,lock,aligned)
    save('mix',alternative)
    data = {k:compare(gray,img,aligned,lock) for k,img in
            [('old',old),('direct',result),('mix',alternative),('draft',flux)]}
    require(data['direct']['stroke_sites']==data['direct']['retained'])
    labels = dict(scan='Исходник',legacy='Черновик FLUX', raw='MOSS RAW',
                  aligned='RAW после совмещения', beforepress='MOSS+ 1.9',
                  result='MOSS Direct', mix='Проба с добавлением FLUX')
    variants = {k:gallery.image(ROOT,assets[k],digest(assets[k])) for k in labels}
    suffix = ' · фрагмент' if 'rect' in item else ''
    notes = [item.get('note',''), f'Размер проверки {r-x} × {b-y} пикселей.']
    gallery.pages.append(dict(title=source.stem+suffix, section='Сохранённый RAW', variants=variants,
        mode='MOSS Direct', warning=False, compact=False, notes=notes, changes=[],
        panels=[p['rect'] for p in panels],labels=labels,stats=dict(panels=len(panels),ink=key['ink_errors'])))
    return dict(name=source.stem, rect=rect, whole='direct' in item, source=j['source_hash'],
                draft=j['draft_hash'],raw=receipt, old=j['output_hash'],direct=digest(assets['result']),
                processing=round(seconds,3), alignment=key['alignment'], checks=key['checks'],
                dark_pixels=key['dark_pixels'], mix_pixels=count, measures=data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(5)
    items = json.loads(local(ROOT/'Logs',args.manifest).read_bytes())
    folder = local(ROOT/'Result',args.output)
    folder.mkdir(parents=True,exist_ok=False)
    gallery = color_compare.Gallery(ROOT)
    rows = [one(gallery,folder,item,i) for i,item in enumerate(items,1)]
    report = dict(sources=items, cases=rows, code=digest(Path(moss_direct.__file__)),
                  comparison=digest(Path(__file__)), opencv=cv2.__version__, numpy=np.__version__)
    (folder/'metrics.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),'utf8')
    path = folder/'Сравнить.html'
    path.write_bytes(gallery.render(destination=path,heading='MOSS+ 1.9 и MOSS Direct',
        about=['Один RAW для каждой пары. Изображения берутся с этого компьютера.',
               'Фрагмент показывает только указанный кадр. Проба с FLUX добавляет 35% цвета черновика в слабые зоны.',
               'Метрики отражают сходство с RAW и сохранение линий. Они не оценивают правильность цвета.']))
    print(path)


if __name__ == '__main__':
    main()
