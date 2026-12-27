"""Opt-in refinement after MOSS 1.1. No previous painted image is an input.

The primary pass can be replayed from verified MOSS artifacts. A separate
optional V5 inference is requested for certain material conflicts. All maps and model evidence stay under the current page log.
"""
from pathlib import Path
import json
import time

import numpy as np
from PIL import Image

import registration
from . import (instance_person, moss_detail, moss_light, palette_memory, panel_light, partial_hair,
               portrait_angles, portrait_context, portrait_support, surface_learning, surface_maps,
               surface_owners, visible_traits)
from .runtime import digest

VERSION = 'moss-plus-1.3'


def _optional(warnings, key, work, default):
    try:
        return work()
    except (InterruptedError,MemoryError):
        raise
    except Exception as exc:
        warnings[key] = str(exc) or type(exc).__name__
        return default


def _last_complete(warnings,finish,result,checks,state):
    """The print pass starts after a complete 1.4.1 transaction, including its palette."""
    try:
        return _optional(warnings,'press',finish,
                         (result,checks,dict(status='unavailable'),state))
    except MemoryError:
        warnings['press'] = 'Недостаточно памяти для последней проверки. Сохранена версия 1.4.1.'
        return result,checks,dict(status='insufficient-memory'),state
    except InterruptedError:
        warnings['press'] = 'Остановлено во время последней проверки. Сохранена версия 1.4.1.'
        return result,checks,dict(status='interrupted'),state


def decode(root, directory, gray, draft, prior, layout, job, stop):
    """The classifier only sees unannotated source pixels and the uncorrected donor."""
    revision = surface_learning.active(root)
    if revision is None:
        return prior,dict(status='inactive')
    path = directory/'aligned.png'
    Image.fromarray(draft).save(path)
    item = surface_maps.task_input(root,directory.parent/'scan.png',path)
    out = directory/'field'
    report = surface_maps.execute(root,out,[item],revision=revision,stop=stop)
    if report['profile']!=revision:
        raise ValueError('Изменился профиль материалов')
    field = surface_maps.read_field(out,0,report,item['scan']['sha256'])
    revised,info = surface_maps.revise(gray,prior,field,layout,job,draft)
    return revised,dict(info,revision=revision,status='hypothesis',report=digest(out/'result.json'),
                        scan=item['scan']['sha256'],aligned=item['draft']['sha256'])


def recognize(root,gray,rows,fragments,cache,stop):
    if not rows and not fragments:
        return [],[],[],{}
    vectors = portrait_context.describe(gray,rows) if rows else []
    reader = visible_traits.Reader(root,cache)
    traits = []
    for row in rows:
        if stop():
            raise InterruptedError('Проверка персонажей остановлена')
        traits.append(reader.head(gray,row['head']))
    probes = portrait_support.observations(gray,fragments,reader,stop)
    return vectors,traits,probes,reader.proof


def portrait_cost(rows,observations,page):
    """Reuse current-page feature vectors. Keep only the direct cost matrix."""
    if observations is None or not 2 <= len(rows) <= 32:
        return None
    vectors,signals = observations[:2]
    if len(vectors)!=len(rows) or len(signals)!=len(rows):
        return None
    from . import actor_memory
    distances = actor_memory.cost(rows,vectors,portrait_context.affinity([],vectors),signals)
    if distances.shape != (len(rows),len(rows)) or not np.isfinite(distances).all():
        return None
    return dict(source=page,ids=[r['id'] for r in rows],cost=distances.tolist())


def palette(gray,draft,source,lock,page,portraits,claims,materials,owners,strength,layout,routes,
            history,vectors,signals,probes,stop,*,parser=None):
    rows = [dict(p,light=routes.get(p.get('frame'))) for p in portraits]
    updated,record,state = palette_memory.transfer(
        gray,draft,source,lock,page,rows,claims,materials,owners,strength,
        vectors,signals,history or palette_memory.Memory(),stop)
    supported = portrait_support.assess(state,probes)
    out,extra,events = partial_hair.refine(
        gray,draft,updated,materials,lock,rows,owners,claims,supported,state,
        layout,routes,stop=stop,parser=parser)
    trace = dict(memory=record,partial=events,support=dict(version=portrait_support.VERSION,
                 angles=portrait_angles.VERSION,fragments=supported))
    return out,extra,trace,state


def final(gray,base,first,proposal,lock,panels,stop):
    if not np.array_equal(moss_light.luma(proposal),moss_light.luma(first)):
        raise ValueError('Палитра изменила яркость')
    if not np.array_equal(first[lock],proposal[lock]):
        raise ValueError('Палитра изменила текст или тушь')
    image,checks,detail = moss_detail.preserve(gray,base,proposal,lock,panels,stop)
    if not all(q['passed'] for q in checks):
        raise ValueError('Уточнение исказило геометрию')
    return image,checks,dict(detail=detail,palette_pixels=int(np.any(first!=proposal,axis=2).sum()),
                            total_pixels=int(np.any(first!=image,axis=2).sum()))


def align(gray,raw,record):
    draft,initial = registration.align(gray,raw)
    if record.get('method')=='local-retry':
        retry = moss_detail.retry(gray,raw,initial)
        if retry is None:
            raise ValueError('Неповторяемое совмещение MOSS')
        draft,initial = retry
    if initial.get('method')!=record.get('method') or abs(initial['selected']-record['selected'])>.00005:
        raise ValueError('Совмещение черновика не воспроизвелось')
    return draft


def refine(root,work,gray,base,first,lock,panels,raw,layout,labels,claims,job,info,old,context,stop,
           *,precise_sha256=None):
    """Prepare a transaction. The caller publishes history only after all checks pass."""
    begin = time.monotonic()
    if job.get('personal_guidance',True) or job.get('config',{}).get('fix_memory',True):
        raise ValueError('MOSS+ работает только в чистом режиме')
    folder = work/'plus'
    folder.mkdir()
    warnings,cache = {},context.context_files
    if stop():
        raise InterruptedError('MOSS+ остановлен')
    draft = align(gray,raw,old['alignment'])
    print('MOSS+ · материалы, силуэты и свет',flush=True)
    rows = old['portraits']
    page = job['source_hash']
    materials,model = _optional(warnings,'materials',lambda:decode(
        root,folder,gray,draft,labels,layout,job,stop),(labels,dict(status='unavailable')))
    routes,light = _optional(warnings,'light',lambda:panel_light.inspect(
        root,gray,layout,job,info,cache,getattr(context,'next_scan',None),stop=stop),
        ({},dict(status='unavailable',rows=[])))
    if stop():
        raise InterruptedError('MOSS+ остановлен')
    detections,proof = [],{}
    if rows:
        detections,proof = _optional(warnings,'silhouette',lambda:instance_person.detect(
            root,gray,cache),([],{}))
    owners,strength,links = surface_owners.attribute(materials,layout,rows,detections)
    del detections
    links['model'] = proof
    extra,heads = _optional(warnings,'angles',lambda:portrait_angles.survey(
        root,gray,layout['panels'],page,cache,rows,stop=stop),([],[]))
    history = context.pigments if info and not info.get('scene_error') else None
    observations = _optional(warnings,'traits',lambda:recognize(
        root,gray,rows,extra+heads,cache,stop),None)
    state,trace,traits = None,{},{}
    proposal,parts = first,np.zeros_like(gray)
    if observations is not None:
        vectors,signals,probes,traits = observations
        proposal,parts,trace,state = _optional(warnings,'palette',lambda:palette(
            gray,draft,first,lock,page,rows,claims,materials,owners,strength,
            layout,routes,history,vectors,signals,probes,stop),(first,parts,{},None))
    if not info or info.get('scene_error') or job.get('independent'):
        state = None
    print('MOSS+ · проверяю каждый штрих',flush=True)
    result,checks,changes = final(gray,base,first,proposal,lock,panels,stop)
    if stop():
        raise InterruptedError('MOSS+ остановлен')
    from . import hand_repair, moss_second

    def validate(result,checks,amended,report):
        if amended is result:
            return result,checks,report
        if not (np.array_equal(amended[lock],result[lock]) and
                np.array_equal(moss_light.luma(amended),moss_light.luma(result))):
            raise ValueError('Нарушена защита рисунка после контрольного прохода')
        verified = moss_light.inspect(gray,base,amended,lock,panels)
        if len(verified)!=len(checks) or not all(q['passed'] for q in verified):
            raise ValueError('Контрольный проход изменил геометрию')
        return amended,verified,report

    def verify(amended,report):
        return validate(result,checks,amended,report)

    retained = {} if (job['config'].get('moss_checks') is True and
                      job['config'].get('skin_consensus') is True) else None

    def second_pass():
        return verify(*moss_second.refine(root,folder,gray,base,result,lock,layout,
                                           light,materials,model,raw.shape[:2][::-1],stop,
                                           handoff=retained))

    def hands_pass():
        return verify(*hand_repair.refine(root,folder,gray,base,result,labels,lock,layout,light,stop))

    result,checks,second = _optional(warnings,'second',second_pass,
                                     (result,checks,dict(status='unavailable')))
    if stop():
        raise InterruptedError('MOSS+ остановлен')
    result,checks,hands = _optional(warnings,'hands',hands_pass,
                                    (result,checks,dict(status='unavailable')))
    version = VERSION
    if job['config'].get('moss_checks') is True:
        from . import moss_checks
        result,checks,state,extra_checks = moss_checks.refine(
            root,folder,gray,base,draft,result,checks,lock,labels,materials,owners,rows,layout,job,
            routes,trace,history,state,stop,verify=validate,optional=_optional,warnings=warnings,
            extra=(light,model,second,retained))
        changes.update(extra_checks)
        version = moss_checks.CONSENSUS_VERSION if retained is not None else moss_checks.VERSION
    if job['config'].get('print_finish') is True and retained is not None:
        print('MOSS+ · восстанавливаю свет и проверяю детали',flush=True)
        # Reuse the in-memory control from this invocation only. The optional
        # light layer will check its source against both earlier reports.
        auxiliary = None
        if (job['config'].get('light_proof') is True and second.get('status')=='abstained'
                and 'source' in retained and 'match' in retained):
            auxiliary = retained['source'],retained['match']
        retained.clear()

        def finish():
            from . import press_finish, press_pattern
            if job['config'].get('material_proof') is True:
                # The proof reuses observations. No additional reader session
                # or identity data from Guide or Fix is allowed here.
                cost = _optional(warnings,'portrait_cost',
                                 lambda:portrait_cost(rows,observations,page),None)
                if cost is not None:
                    trace['portrait_cost'] = cost
            reports = dict(changes,hands=hands,second=second,model=model,light=light,
                           trace=trace,owners=links,source=page)
            image,updated,log = press_finish.refine(
                root,folder,gray,base,result,lock,panels,labels,materials,owners,claims,
                rows,layout,reports,checks,raw,draft,observations,cache,job,precise_sha256,stop,
                state=state,strength=strength,unaltered=first,auxiliary=auxiliary)
            next_state = press_pattern.publish(state,page,log['patterns']['observed'],
                                               model.get('revision'))
            review = log.get('review') or {}
            if next_state is not None and review.get('costume') and not job.get('independent'):
                from . import press_thread
                next_state = _optional(warnings,'thread',lambda:press_thread.publish(
                    next_state,page,press_thread.accepted(review),model.get('revision')),next_state)
            return image,updated,log,next_state

        result,checks,press,state = _last_complete(warnings,finish,result,checks,state)
        changes['press'] = press
        if press['status']=='hypothesis':
            version = press['version']
    changes['total_pixels'] = int(np.any(first!=result,axis=2).sum())
    if 'press' not in changes and stop():
        raise InterruptedError('MOSS+ остановлен')
    pins = {}
    for key,arr in [('materials',materials),('owners',owners),('strength',strength),('fragments',parts)]:
        path = folder/(key+'.png')
        Image.fromarray(arr).save(path)
        pins[key] = digest(path)
    if (digest(Path(job['source']))!=page or digest(work/'report.json')!=old['report_sha256']
            or digest(work/'baseline.png')!=old['baseline_sha256']):
        raise ValueError('Изменились материалы проверки MOSS+')
    data = dict(version=version,status='hypothesis',source=page,baseline=old['baseline_sha256'],
                parent=old['report_sha256'],maps=pins,model=model,traits=traits,owners=links,
                light=light,trace=trace,checks=checks,warnings=warnings,second=second,hands=hands,**changes,
                seconds=round(time.monotonic()-begin,3))
    log = folder/'report.json'
    log.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    summary = {k:v for k,v in data.items() if k not in ('owners','light','checks','traits','trace')}
    summary.update(report_sha256=digest(log),page=checks[-1],portraits=len(rows),
                   silhouettes=len(links['figures']),variants=len(extra)+len(heads))
    return result,summary,state
