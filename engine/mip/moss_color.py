"""Opt-in local colour and lighting pass on the grid of a checked page."""
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

from . import context_backends as back, moss_light, moss_finish, portrait_context as pc, scene_layout
from .runtime import digest, local

VERSION = 'moss-light-1.1'


def signature(root):
    """Expected identity for saved RAW. Does not read model weights."""
    specs = json.loads((root/'artifacts.json').read_text('utf-8-sig'))
    vae = next(x for x in specs if x['name']=='flux2-vae.safetensors' and x['kind']=='model')
    return dict(model=digest(root/'Config/moss-probe.json'),vae=vae['sha256'],
                worker=digest(root/'engine/moss_worker.py'))


def verified(root, cache):
    back.weights(root, ('mossclip','moss','mosslora'), cache, pack='moss')
    proof = signature(root)
    path = local(root/'models',Path('flux2-vae.safetensors'))
    stat = path.stat()
    key = (str(path),stat.st_size,stat.st_mtime_ns,proof['vae'])
    if key not in cache:
        if digest(path)!=proof['vae']:
            raise ValueError('Bad MOSS VAE digest')
        cache[key] = True
    return proof


def run(root, folder, stop, *, resident=False,second=False):
    """The review process already holds local_gpu_job during this child call."""
    cmd = [str(root/'engine/studio_runtime/py/python.exe'),'-X','utf8','-u',
           str(root/'engine/moss_worker.py'),str(folder.resolve())]
    if resident:
        cmd.append('--resident')
    if second:
        if not resident:
            raise ValueError('Второй проход требует отдельной загрузки модели')
        cmd.append('--second')
    name = 'resident.log' if resident else 'inference.log'
    with (folder/name).open('xb') as log:
        begin = time.monotonic()
        with subprocess.Popen(cmd,cwd=root/'engine',stdout=log,stderr=subprocess.STDOUT) as proc:
            try:
                while proc.poll() is None:
                    if stop():
                        raise InterruptedError('MOSS остановлен')
                    if time.monotonic()-begin>900:
                        raise TimeoutError('MOSS превысил 15 минут на страницу')
                    time.sleep(.35)
                if proc.returncode==75 and resident and not second and not stop() and not (folder/'raw.png').exists():
                    print('MOSS · повторяю с обычной выгрузкой весов',flush=True)
                    return run(root,folder,stop)
                if proc.returncode:
                    raise RuntimeError(f'MOSS завершился с кодом {proc.returncode}. См. moss/{name}')
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()


def load_raw(folder, weights, source):
    path = folder/'raw.png'
    receipt = folder/'raw.json'
    if receipt.stat().st_size > 65536:
        raise ValueError('Слишком большой журнал слоя MOSS')
    proof = json.loads(receipt.read_text('utf8'))
    needed = dict(source=source,sha256=digest(path),manifest=weights['model'],seed=7,
                  layers=252,steps=30,cfg=3,sampler='er_sde')
    if not isinstance(proof,dict) or not all(proof.get(k)==v for k,v in needed.items()):
        raise ValueError('MOSS не подтвердил происхождение черновика')
    with Image.open(path) as im:
        if min(im.size)<320 or max(im.size)>1152 or im.mode!='RGB':
            raise ValueError('MOSS вернул неожиданный формат')
        return np.array(im),proof


def evidence(folder, shape, info):
    for key in ('recognition','materials'):
        sha = info.get('masks',{}).get(key)
        if not sha:
            continue
        path = folder/'context'/(key+'.png')
        if digest(path)!=sha:
            raise ValueError('Материалы Context изменились')
        with Image.open(path) as im:
            if im.mode!='L' or im.size!=shape[::-1]:
                raise ValueError('Материалы в другой системе координат')
            return np.array(im), key
    return np.zeros(shape,np.uint8), None


def missing_evidence(gray, analysis, job):
    """Local recognition after a Context fallback. Not a permission to paint."""
    import semantic
    from . import color_engine as ce, context_color as cc
    source = cc.source_labels(analysis)
    if source.shape!=gray.shape:
        raise ValueError('Некорректная геометрия исходных материалов')
    vote = analysis.get('colour_vote')
    materials = source.copy()
    if vote is not None:
        if vote.shape!=gray.shape:
            raise ValueError('Некорректная геометрия подсказки сегментации')
        eligible = source!=cc.OBJECT
        materials[eligible & ((vote==1)|(vote==2))] = cc.SKIN
        for label in (cc.HAIR,cc.CLOTH):
            materials[eligible & (vote==label)] = label
    exclude = ce.lettering(gray,job)
    for box in job['boxes'][1]:
        semantic.crop(exclude,box)[:] = True
    materials[exclude] = 0
    return materials, 'parser-vote' if vote is not None else 'source'


def compose(gray, base, lock, panels, raw, rows, page, materials, routes, history, stop, *, extended=False):
    retry = None
    if extended:
        from . import moss_detail
        retry = moss_detail.retry
    field, q, alignment, aligned = moss_light.donor_field(gray,raw,include_rgb=True,retry=retry)
    lights = moss_light.pigments(gray,base,lock,field,q,rows)
    del field
    linked,claims,actions,following = pc.stabilize(
        gray,rows,page,materials,lights,history,routes)
    del lights
    image, check = moss_light.render(gray,base,lock,panels,linked,stop=stop)
    del linked
    image, checked, audit = moss_finish.finish(
        gray,base,image,lock,panels,aligned,q,rows,claims,stop)
    if checked is not None:
        check['checks'] = checked
    if alignment.get('method')=='local-retry':
        image,check['restriction'] = moss_detail.restrict(gray,base,lock,aligned,materials,image)
        checks = moss_light.inspect(gray,base,image,lock,panels)
        if not all(item['passed'] for item in checks):
            raise ValueError('Повторное совмещение MOSS не выдержало проверку панелей')
        check['checks'] = checks
    check['finish'] = audit
    return image,claims,following,dict(check,portraits=rows,adjustments=actions,alignment=alignment)


def publish(root, folder, gray, base, job, analysis, context, stop, report):
    from . import color_engine as ce
    if job['config'].get('personal_guidance',True) or job.get('color_generator')!='flux':
        raise ValueError('MOSS поддерживает чистый режим с FLUX')
    if stop():
        raise InterruptedError('MOSS остановлен')
    start = time.monotonic()
    work = folder/'moss'
    work.mkdir()
    panels = analysis['graph']['panels']
    base_mode = report['mode']
    if base_mode=='context':
        Image.fromarray(base).save(folder/'context-2.1.png')
        report['context_sha256'] = digest(folder/'context-2.1.png')
    info = report.get('context',{})
    labels, kind = evidence(folder,gray.shape,info)
    if kind is None:
        labels,kind = missing_evidence(gray,analysis,job)
    Image.fromarray(labels).save(work/'materials.png')
    cache = context.context_files
    print('MOSS · сверяю модели и портреты',flush=True)
    weights = verified(root,cache)
    Image.fromarray(gray).save(work/'scan.png')
    source = digest(work/'scan.png')
    rows = pc.portraits(root,gray,panels,job['source_hash'],cache)
    layout = scene_layout.inspect(root,gray,panels,rows,job['source_hash'],cache)
    (work/'layout.json').write_text(json.dumps(layout,indent=2,allow_nan=False),encoding='utf8')
    pc.keypoints(root,work,gray,rows)
    if stop():
        raise InterruptedError('MOSS остановлен')
    print('MOSS · художественный свет',flush=True)
    extended = job.get('color_engine')=='moss_plus'
    if extended:
        run(root,work,stop,resident=True)
    else:
        run(root,work,stop)
    raw,proof = load_raw(work,weights,source)
    if (digest(work/'scan.png')!=source or digest(Path(job['source']))!=job['source_hash']):
        raise ValueError('Изменился исходник MOSS')
    # Never carry a guessed light from an unrelated box. A newly discovered
    # frame still gets an independent geometry check even without a light cue.
    original = {p['id']:r['light'] for p,r in zip(panels,info.get('light',[]))}
    routes = {p['id']:original.get(p.get('parent')) for p in layout['panels']}
    checks = list(panels)
    seen = {p['id'] for p in panels}
    checks.extend(p for p in layout['panels'] if p['id'] not in seen)
    lock = ce.protected(gray,job)|ce.lettering(gray,job)
    previous = context.moss_history if info and not info.get('scene_error') else []
    result,claims,following,data = compose(
        gray,base,lock,checks,raw,rows,job['source_hash'],labels,routes,previous,stop,extended=extended)
    Image.fromarray(claims.astype('uint16')).save(work/'claims.png')
    data.update(version=VERSION,base=base_mode,source=job['source_hash'],weights=weights,
                detector=digest(root/'Config/portrait-weights.json'),portrait_version=pc.VERSION,
                layout=dict(sha256=digest(work/'layout.json'),version=layout['version'],
                            panels=len(layout['panels']),bodies=len(layout['bodies']),
                            overlays=len(layout['overlays']),assigned=sum(bool(r['body']) for r in rows)),
                evidence=kind,materials=digest(work/'materials.png'),
                claims=digest(work/'claims.png'),draft=proof,status='hypothesis',
                changed=int(np.any(result!=base,axis=2).sum()),locked=int(lock.sum()),
                seconds=round(time.monotonic()-start,3))
    (work/'report.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    context.moss_history = following if info and not info.get('scene_error') else []
    audit = {k:v for k,v in data.items() if k not in ('portraits','checks')}
    audit.update(report_sha256=digest(work/'report.json'),portraits=len(rows),page=data['checks'][-1])
    if extended:
        try:
            from . import moss_plus
            Image.fromarray(result).save(work/'baseline.png')
            audit['baseline_sha256'] = digest(work/'baseline.png')
            original = dict(data,report_sha256=audit['report_sha256'],baseline_sha256=audit['baseline_sha256'])
            extra = {}
            if job['config'].get('print_finish') is True:
                extra['precise_sha256'] = report.get('precise_sha256')
            result,notes,state = moss_plus.refine(root,work,gray,base,result,lock,checks,raw,layout,
                                                labels,claims,job,info,original,context,stop,**extra)
            report['moss_plus'] = notes
            context.pigments = state
        except Exception as exc:
            # Late cancellation also retains the last complete render.
            context.pigments = None
            report['moss_plus_fallback'] = str(exc) or type(exc).__name__
            print('Сохраняю MOSS · уточнение MOSS+ пропущено',exc,flush=True)
    return result,audit
