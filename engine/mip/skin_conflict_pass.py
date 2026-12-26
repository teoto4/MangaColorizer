"""Run a second material reading only on unresolved, supported skin conflicts."""

from pathlib import Path
import time

import numpy as np
from PIL import Image

from . import moss_second, skin_conflicts, surface_maps, surface_warmth
from .runtime import digest


def refine(root,folder,gray,base,image,lock,labels,materials,owners,layout,light,
           model,second,evidence,stop):
    """Use only the aligned donor from this run. Never re-use a cached page by name."""
    start = time.monotonic()
    report = dict(version=skin_conflicts.VERSION,changed=0)
    if second.get('status')!='abstained':
        return image,dict(report,status='not-needed')
    if stop():
        raise InterruptedError('Сверка кожи остановлена.')
    if (model.get('status')!='hypothesis' or not model.get('revision')
            or second.get('version')!=moss_second.VERSION
            or second.get('adapter')!=moss_second.ADAPTER
            or second.get('source')!=model['scan']
            or second.get('transfer',{}).get('changed')!=0
            or not light.get('rows') or not layout.get('panels')
            or not {'source','field','match'}<=evidence.keys()
            or evidence['match']<=.81 or round(evidence['match'],5)!=second.get('aligned')):
        raise ValueError('Не удалось подтвердить дополнительный черновик.')
    directory = folder/'second'
    scan = folder.parent/'scan.png'
    if (digest(directory/'raw.json')!=second['secondary'] or digest(scan)!=model['scan']
            or digest(folder/'field/result.json')!=model['report']):
        raise ValueError('Изменились материалы первого прохода.')
    checker = skin_conflicts.Consensus(gray,base,image,lock,layout['panels'],light['rows'],
            labels,materials,owners,evidence['field'],evidence['source'])
    report.update(probe=checker.preflight(),first=model['report'],source=model['scan'],
                  secondary=second['secondary'],revision=model['revision'],
                  code={p.stem:digest(p) for p in (Path(__file__),Path(skin_conflicts.__file__),
                        Path(surface_warmth.__file__),Path(surface_maps.__file__))})
    if not report['probe']['needed']:
        return image,dict(report,status='no-conflict')
    print('MOSS+ · сверяю две карты материалов на крупных участках',flush=True)
    out = folder/'consensus'
    out.mkdir()
    target = out/'aligned.png'
    with target.open('xb') as f:
        Image.fromarray(evidence['source']).save(f,'PNG')
    sample = surface_maps.task_input(root,scan,target)
    record = surface_maps.execute(root,out/'field',[sample],revision=model['revision'],stop=stop)
    if (record['profile']!=model['revision'] or sample!=surface_maps.task_input(root,scan,target)
            or sample['scan']['sha256']!=model['scan']):
        raise ValueError('Изменился профиль или источник проверки.')
    field = surface_maps.read_field(out/'field',0,record,model['scan'])
    if stop():
        raise InterruptedError('Сверка кожи остановлена.')
    proposed,summary = checker.apply(field)
    if summary['changed']!=int(np.count_nonzero(np.any(image!=proposed,axis=2))):
        raise ValueError('Не совпало число изменений кожи.')
    if summary['changed']:
        path = out/'prior.png'
        with path.open('xb') as f:
            Image.fromarray(image).save(f,'PNG')
        report['prior'] = digest(path)
    return proposed,dict(report,**summary,status='applied' if summary['changed'] else 'abstained',
                         aligned=sample['draft']['sha256'],report=digest(out/'field/result.json'),
                         seconds=round(time.monotonic()-start,3))
