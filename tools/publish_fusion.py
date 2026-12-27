"""Verify every layer and export a portable local pairwise review of a completed trial."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from colour_trial import read,save,checked,check
from fusion_trial import inputs,validated
from score_colour_trial import rgb
from mip.runtime import digest,local
from mip import color_compare,fusion_light as fusion,moss_light as ml,moss_direct as direct


def measure(gray,moss,raw,final,prob,lock):
    """Fixed interiors. Agreement with a donor is not a semantic ground truth."""
    aligned,_ = direct.align(gray,raw)
    eligible = (gray>64)&~lock
    k = max(3,round(max(gray.shape)/180))
    erode = np.ones((2*k+1,2*k+1),'uint8')
    fg = eligible&(cv2.erode(prob,erode)>=.91)
    bg = eligible&(cv2.dilate(prob,erode)<=.09)
    def mean(a,mask):
        return round(float(a[mask].mean()),3) if mask.any() else None
    def high(a):
        return a-cv2.GaussianBlur(a,(0,0),2.1)
    def light(a):
        return cv2.blur(a,(2*k+1,2*k+1))
    fy,my = ml.luma(aligned),ml.luma(moss)
    values = {}
    for key,layer in [('flux',aligned),('moss',moss),('fusion',final)]:
        y = ml.luma(layer)
        values[key] = dict(bg_chroma=mean(np.ptp(layer,axis=2),bg),
                           bg_light_delta=mean(np.abs(light(y)-light(fy)),bg),
                           fg_detail_delta=mean(np.abs(high(y)-high(my)),fg),
                           fg_chroma=mean(np.ptp(layer,axis=2),fg))
    return dict(background=int(bg.sum()),foreground=int(fg.sum()),scores=values)


def copied(item,dest):
    file = checked(item)
    with file.open('rb') as src,dest.open('xb') as f:
        shutil.copyfileobj(src,f)
    check(digest(dest)==item['sha256'])
    return dest


def page(gallery,folder,revision,dest,index,notes):
    record = folder/'layers.json'
    data = validated(read(record))
    run = read(revision/'run.json')
    check(run['stamp']==dict(code=digest(Path(fusion.__file__)),layers=digest(record)))
    check(run['name']==data['name'] and data['direct_code']==digest(Path(direct.__file__)))
    gray,moss,raw,mattes,body,lock,panels = inputs(data)
    image = rgb(run['final'])
    original = cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
    check(image.shape==original.shape)
    alpha = rgb(run['mask'])[:,:,0]
    fg = fusion.extend_surface(moss,fusion.silhouette(gray,mattes,body),lock)
    check(np.array_equal(np.rint(fg*255).astype('uint8'),alpha))
    # Solid ink interiors may have verified MOSS reflections. The ink
    # outline, the lettering lock and every strong stroke are still tested.
    protected = lock|((gray<=32)&(ml.luma(moss)==gray))
    checks = direct.audit(gray,original,image,protected,panels)
    check(checks==run['report']['checks'] and all(c['edges']==c['retained'] for c in checks))
    check(not np.any(lock & np.any(image!=original,axis=2)))
    metrics = measure(gray,moss,raw,image,fg,lock)
    name = data['name']
    check(name and Path(name).name==name and name not in ('.','..'))
    title = name+('' if data['whole'] else ' · фрагмент')
    target = local(dest,Path(name+('' if data['whole'] else '-crop')+'.png'))
    images,labels,hashes = {},{},{}
    files = dest/'Слои'
    files.mkdir(exist_ok=True)
    label = dict(native='MOSS Native',controlled='MOSS Native',moss='MOSS')[data['origin']]
    print_name = label+(' · контроль панелей' if data['origin']=='controlled' else ' · Direct')
    for key,caption,art in [('scan','Оригинал',data['scan']),('raw','FLUX.2 klein · RAW',data['flux']),
                            ('moss_raw',label+' · RAW',data['raw']),('beforepress',print_name,data['print']),
                            ('result','FLUX + MOSS',run['final']),('mask','Вес MOSS на фигурах',run['mask'])]:
        suffix = checked(art).suffix.lower()
        check(suffix in ('.png','.jpg','.jpeg'))
        path = target if key=='result' else files/f'{index:02}-{key}{suffix}'
        copied(art,path)
        with Image.open(path) as im:
            if key in ('raw','moss_raw'):
                caption += f' {im.width}×{im.height}'
            else:
                check(im.size==gray.shape[::-1])
            im.verify()
        images[key] = gallery.image(dest,path,art['sha256'])
        labels[key] = caption
        hashes[key] = art['sha256']
    info = []
    if notes:
        info.append(notes)
    if run['report']['direct_review']:
        info.append('Старая проверка Direct отметила отклонение яркости или градиентов. Проверьте освещение визуально.')
    if data.get('direct',{}).get('recovery',{}).get('rollback'):
        info.append('Резервная обработка MOSS Direct вернула яркость скана.')
    info.append('На маске светлые области получают больше цвета от MOSS. В тёмных преобладает FLUX.')
    stats = dict(panels=len(panels),lines=f"{checks[-1]['retained']:,}".replace(',',' '),ink=0)
    gallery.pages.append(dict(title=title,section='Свет и детали',variants=images,mode='FLUX + MOSS',
                            warning=False,compact=False,notes=info,changes=[],panels=data['panels'],labels=labels,
                            width=gray.shape[1],height=gray.shape[0],stats=stats))
    return dict(name=name,whole=data['whole'],size=list(gray.shape[::-1]),sha256=hashes,
                panels=checks,metrics=metrics,protection=run['report']['paper_pixels'],
                direct_review=run['report']['direct_review'],seconds=run['seconds'])


def publish(evidence,revision,output,count,notes=None):
    check(0<count<=100)
    check(not output.exists(),'Use a new folder for the review')
    if notes is None:
        notes = ['']*count
    check(len(notes)==count and all(isinstance(s,str) for s in notes))
    gallery = color_compare.Gallery(ROOT)
    data = []
    for i in range(1,count+1):
        for folder in (evidence,revision):
            local(folder,Path(str(i))).relative_to(folder)
            check((folder/str(i)).is_dir(),'Both trials must include all selected pages')
    output.mkdir(parents=True)
    for i in range(1,count+1):
        res = page(gallery,evidence/str(i),revision/str(i),output,i,notes[i-1])
        print(res['name'],res['metrics']['scores'],flush=True)
        data.append(res)
    report = dict(version=fusion.VERSION,code=digest(Path(fusion.__file__)),tool=digest(Path(__file__)),
                  opencv=cv2.__version__,numpy=np.__version__,cases=data)
    save(output/'Слои'/'metrics.json',report)
    dest = output/'Сравнить.html'
    content = gallery.render(destination=dest,heading='FLUX + MOSS · сравнение',
                about=['По умолчанию слева MOSS, справа гибрид. В любом списке доступны оба RAW и скан.',
                       'Ползунок позволяет совместить границы. Пробел меняет варианты местами.',
                       'При масштабе 100% один пиксель соответствует точке оригинала. RAW показан в масштабе скана.',
                       'Для переноса сохраните папку целиком со всеми слоями.'])
    with dest.open('xb') as f:
        f.write(content)
    return report


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('evidence',type=Path)
    cli.add_argument('revision',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--count',type=int,required=True)
    cli.add_argument('--notes',type=Path)
    args = cli.parse_args()
    cv2.setNumThreads(5)
    publish(local(ROOT/'Logs',args.evidence),local(ROOT/'Logs',args.revision),local(ROOT/'Result',args.output),
            args.count,read(local(ROOT/'Logs',args.notes)) if args.notes else None)
