"""Produce a pair with a checked story plan. Only the adviser sees the selected inputs."""
import json
from pathlib import Path
import re
import uuid

import ai_memory
import book_context
import ai_plan
import book_pairs as bp
import manga_ai as ai
import story_release as release
from mip.cloth_book import ensure
from mip.runtime import digest, fingerprint, local

ZONE_NOTE = (
    'Зона обозначает покрытие торса или таза одеждой. Узкие самостоятельные аксессуары, '
    'например браслеты, наручи, чокер, ошейник, подвязки, повязки на запястье и ремешки '
    'на предплечье, описывай с zone=accessory, если они не прикрывают торс или таз. '
    'То же верно для обуви, перчаток, отдельных чулок и самостоятельных рукавов без лифа. '
    'При этом втачной рукав рубашки относится к самой рубашке. Отдельная видимая деталь на '
    'руке или ноге не свидетельствует, что человек надел рубашку или брюки. '
    'Сверяй видимую форму и крепление по скану. Не меняй имя предмета при смене ракурса. '
    'Не помечай обычный верх или низ аксессуаром. Для настоящего возврата одежды всё так же '
    'нужны видимый край, шов или событие и точные change и return_basis. '
    'У открытой конструкции проверяй, что она действительно закрывает в этом кадре. '
    'Видимый верх с открытым низом означает zone=upper. Ремешок на бедре сам по себе '
    'не расширяет покрытие до both. Запись bare об открытой зоне действует и при '
    'неизменном названии вещи. Если скан явно показывает ранее скрытый участок вещи, '
    'опиши конкретную видимую границу и укажи return_basis=visual и change. '
    'Не выдумывай переодевание ради проверки.'
)


def wardrobe_window(record, number, cast, review='', limit=28):
    """Keep the same transport budget without losing open zones to alphabetical order."""
    earlier=(p for p in record['pages'] if p['number']<number)
    history=max(earlier,key=lambda p:p['number'],default={}).get('wardrobe',[])
    if len(history)<=limit:
        return history
    owners={str(c['owner']).casefold() for c in cast}
    message=review.casefold()
    def priority(index):
        key,state=history[index]
        ref=key[1].casefold()
        owner=ref if len(key)==3 else ref.split('.',1)[0]
        exact=bool(message) and (ref in message if len(key)==2 else owner+'.' in message)
        guarded=state in ('bare','removed','detached')
        return exact, guarded, owner in owners, index
    chosen=sorted(range(len(history)),key=priority,reverse=True)[:limit]
    return [history[i] for i in sorted(chosen)]


def describe(rows, index, selected, overview, record, provider, ask=None):
    transport=ask or ai.ask
    hints=[]
    def guided(name,task,data,images):
        review=data.get('review','')
        history=wardrobe_window(record,index+1,data['cast'],review)
        if review and any(s in review.lower() for s in ('не поместил','сократи адреса','сократи названия')):
            hints.append('В английских at и where оставь по 1–3 слова, например left wrist, '
                         'right floor, upper right. При совпадении состояния и владельца '
                         'группируй парные детали одной вещи в кадре. Не сокращай ID и не '
                         'объединяй персонажей. Оставь все панели, границы и перемещения. '
                         'Подробности сохрани в evidence и в описании действия.')
        return transport(name,task,dict(data,zone_guide=' '.join([ZONE_NOTE,*hints]),wardrobe=history),images)
    ctx=ai_plan.analyze(rows,index,selected,overview,record,provider,ask=guided)
    return dict(ctx,zone_guide=' '.join([ZONE_NOTE,*hints]))


def missing_runtime(root):
    """Cheap desktop preflight only. The worker verifies weights before inference."""
    required=[root/'engine/studio_runtime/py/python.exe',
              root/'engine/studio_runtime/comfy/comfy/sd.py',
              root/'models/panels.onnx',root/'models/flux2-vae.safetensors']
    missing=[p.relative_to(root).as_posix() for p in required if not p.is_file()]
    model_dir=root/'models/moss-probe'
    for spec in json.loads((root/'Config/moss-probe.json').read_text('utf-8-sig')).values():
        file=local(model_dir,Path(spec['name']))
        if not file.is_file() or file.stat().st_size!=spec['bytes']:
            missing.append(file.relative_to(root).as_posix())
    return missing


def cached(path,build):
    if path.exists():
        doc=json.loads(path.read_bytes())
        ensure(doc['sha256']==fingerprint(doc['value']),'Изменился сохранённый план. Сверьте кэш анализа.')
        return doc['value']
    value=build()
    bp.exclusive(path,bp.serialize(dict(sha256=fingerprint(value),value=value)))
    return value


def render(job,row,ctx):
    scan=row['scan']
    n=scan['position']+1
    item=dict(sha256=scan['sha256'],prompt=ctx['prompt'],index=n,action='color')
    path=local(bp.ROOT/'input',Path(scan['file']))
    prepared=release.scan(path,job/'scans'/f'{n:03}.png',item)
    log=job/f'{n:03}-{uuid.uuid4().hex}.log'
    # The existing GPU worker deduplicates by the complete native recipe, not filename.
    release.worker(job,prepared,log)
    tags=re.findall(r'^SCENE_PROBE ([a-f0-9]{64})\s*$',log.read_text('utf8',errors='replace'),re.M)
    ensure(len(tags)==1,'MOSS не подтвердил готовность. См. '+log.name)
    raw,info=release.verify(job,prepared,tags[0])
    ctx['render']=dict(recipe=tags[0],source=prepared['scan'],seed=7,steps=30,cfg=3,
                       sampler='er_sde',fan=0,raw=info['sha256'])
    return dict(file=raw.relative_to(bp.ROOT).as_posix(),sha256=info['sha256'])


def produce(base,rows,selected,pending,provider,export,notify,stop):
    ai.check_provider(provider)
    cfg=ai.settings()
    label=ai.LABELS[provider]
    for i in selected:
        row=rows[i]
        ensure(row['mode']!='oversize','Слишком большой скан. Разрешение не менялось.')
        ensure(digest(local(bp.ROOT/'input',Path(row['scan']['file'])))==row['scan']['sha256'],
               'Изменился исходник. Обновите список.')
    key=fingerprint(dict(book=base.name,provider=provider,rows=[rows[j] for j in selected],
                         total=len(rows),policy=ai.contract('page'),overview=ai.contract('overview'),zones=ZONE_NOTE,
                         implementation=[digest(Path(m.__file__)) for m in (ai_plan,ai_memory,ai_plan.direction)]))
    job=local(release.ROOT/'Logs',Path('manga-ai',key))
    job.mkdir(exist_ok=True,parents=True)
    size=cfg['overview_group']
    with release.lock(job):
        outline=book_context.best(base,rows=rows,selected=selected)
        if outline:
            overviews=outline['sections']
            notify('message','Продолжаю с сохранённым обзором этой книги.')
        else:
            overviews=[]
            known=ai_memory.snapshot(base)
            known['pages']=[p for p in known['pages'] if 1<=p['number']<=len(rows)
                            and rows[p['number']-1]['scan']['sha256']==p['scan']]
            if known.get('outline',{}).get('sources')!=book_context.sources(rows):
                known.pop('outline',None)
            for start in range(0,len(selected),size):
                if stop():
                    return True
                group=selected[start:start+size]
                notify('message',f'{label} · обзор {start+1}–{start+len(group)} из {len(selected)}')
                def overview():
                    data=ai_plan.group_data(rows,selected,group,overviews,known)
                    return ai.ask(provider,'overview',data,[ai_plan.contact(rows,group)])
                result=cached(job/f'overview-{start}.json',overview)
                ai.validate(result,ai.SCHEMAS['overview'])
                overviews.append(dict(numbers=[i+1 for i in group],**result))
            outline=book_context.save(base,rows,selected,overviews,provider)
        ai_memory.rebuild(base)
        eligible=list(selected)
        for i in pending:
            if stop():
                return True
            notify('message',f'{label} · панели, персонажи и палитра · лист {i+1}')
            # Include text from previous pairs of this book only if their originals still match.
            rec=ai_memory.snapshot(base)
            rec['pages']=[p for p in rec['pages'] if 1<=p['number']<=len(rows)
                          and rows[p['number']-1]['scan']['sha256']==p['scan']]
            if outline:
                rec['outline']=outline
            else:
                rec.pop('outline',None)
            rec.pop('palette_index',None)
            plan=job/f'plan-{i+1}-{fingerprint(rec)}.json'
            try:
                ctx=cached(plan,lambda:describe(rows,i,eligible,overviews,rec,provider))
            except ai.AnalysisRefused:
                item=bp.note_refusal(base,rows,i)
                eligible.remove(i)
                # The joint overview may have incorporated the withheld scan, even
                # in later sections. Continue from verified per-page facts only.
                overviews=[]
                outline=None
                ai_memory.rebuild(base)
                notify('withheld',item)
                continue
            ai.validate(ctx['analysis'],ai.SCHEMAS['page'])
            if stop():
                return True
            notify('message',f'MOSS · цвет в исходном размере · лист {i+1}')
            raw=render(job,rows[i],ctx)
            notify('message',f'Собираю Original и Remake · лист {i+1}')
            export(i,raw,ctx)
    return False
