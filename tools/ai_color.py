"""Produce a pair with a checked story plan. Only the adviser sees the selected inputs."""
import json
from pathlib import Path
import re
import uuid

import ai_memory
import book_context
import ai_plan
import plan_check
import dialogue_detail
import scan_advice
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
    owners={book_context.key(c['owner']) for c in cast}
    message=review.casefold()
    def priority(index):
        key,state=history[index]
        ref=key[1].casefold()
        owner=ref if len(key)==3 else ref.split('.',1)[0]
        exact=bool(message) and (ref in message if len(key)==2 else owner+'.' in message)
        guarded=state in ('bare','removed','detached')
        return exact, guarded, book_context.key(owner) in owners, index
    chosen=sorted(range(len(history)),key=priority,reverse=True)[:limit]
    return [history[i] for i in sorted(chosen)]


def describe(rows, index, selected, overview, record, provider, ask=None, *, prepared=None):
    transport=ask or ai.ask
    pair=prepared.comparison() if prepared and prepared.record['changed'] else None
    def compare_views(name,task,data,images):
        if pair:
            data,images=scan_advice.attach(data,images,index+1,*pair)
        return transport(name,task,data,images)
    hints=[]
    checks=[]
    captions=[]
    location=[]
    section=next((x for x in overview if index+1 in x['numbers']),{})
    def read(name,task,data,images):
        if not location and name=='grok' and rows[index]['mode']!='preserve' and min(images[0].size)>=512:
            location.append(plan_check.setting_check(images[0].convert('L'),
                lambda payload,views:transport(name,'source_scene',payload,views)))
        if location and location[0] and location[0]['reading']['evidence']:
            data=dict(data,setting_check=location[0]['reading'],
                      zone_guide=data['zone_guide']+plan_check.SETTING_NOTE)
        # A packed neighbour/cover sheet leaves a fourth slot for the original
        # dialogue crops. An independent detail check may already occupy it.
        has_room=bool(pair and len(images)==4 and
                      all(s.startswith(('context ','color original ')) for s in data['images'][1:]))
        if not captions:
            captions.append(dialogue_detail.prepare(bp.ROOT,name,images[:1] if has_room else images))
        if captions[0] and (len(images)<4 or has_room):
            sheet,coords=captions[0]
            data=dict(data,images=[*data['images'],dialogue_detail.LABEL],xy_1000=coords)
            images=[*images,sheet]
        return compare_views(name,task,data,images)
    def guided(name,task,data,images):
        if task=='shorten':
            return transport(name,task,data,images)
        review=data.get('review','')
        history=wardrobe_window(record,index+1,data['cast'],review)
        if 'bare area needs' in review.lower():
            hints.append('Поле bare заполняй только у видимой части тела с kind=body, '
                         'известным владельцем и явно открытой зоной. Иначе оставь пустым.')
        if review and any(s in review.lower() for s in ('не поместил','сократи адреса','сократи названия','сократите названия')):
            hints.append('В английских at и where оставь по 1–3 слова, например left wrist, '
                         'right floor, upper right. Не сокращай уже известные ID и не '
                         'объединяй персонажей. Оставь все панели, границы и перемещения. '
                         'В scene дай предельно короткое действие. Для action в at оставь '
                         'форму и точную кромку. Сохрани все достоверные цвета и следы. '
                         'Подробности сохрани в evidence и в описании действия.')
        answer=read(name,task,dict(data,zone_guide=' '.join([ZONE_NOTE,*hints]),wardrobe=history),images)
        query=plan_check.questions(answer,data,section.get('cast'))
        # A compiler retry can fix one field and introduce a different
        # unclassified garment. Check that new plan too, at most once.
        if query and (not checks or (len(checks)==1 and review and query['garments'])):
            response,detail=plan_check.compare(query,images,
                lambda payload,views:compare_views(name,'check_plan',payload,views))
            checks.append(dict(task=fingerprint(ai.contract('check_plan')),reply=response,
                               original=answer))
            try:
                resolved=plan_check.reconcile(answer,query,response)
            except plan_check.UnclearGarment:
                # The check was OK but the proposed object itself may not be
                # clothing. Never infer worn from an unverified fragment.
                resolved=None
            if resolved is None or any(row['match'] for row in response['owners']):
                # A different actor may invalidate a whole panel. Never paste
                # a corrected synopsis over the previous material assignments.
                recheck=dict(data,images=query['images'],wardrobe=history,zone_guide=ZONE_NOTE,
                    scan_check=response,review=(
                    'Перечитай исходную страницу с отдельным разбором scan_check. '
                    'Перепроверь, кто кому отвечает и кто держит предмет. Согласуй synopsis, '
                    'action, владельцев и цвета в каждом кадре. Выделяй кадры по границам '
                    'рисунка. Предложенные связи используй только при совпадении примет. '
                    'Не добавляй кадр для увеличенного фрагмента. Сверь общий план и фон, '
                    'не объединяй людей из массовки и главную пару только по одежде. '
                    'Видимая одежда требует worn, detached или состояния смещения. '
                    'Если вещь не подтверждается, не назначай её по одному пятну. '
                    'Опиши неясную границу в uncertain. Сохрани прямые обращения и имена.'))
                return read(name,'page',recheck,detail)
            return resolved
        return answer
    ctx=ai_plan.analyze(rows,index,selected,overview,record,provider,ask=guided)
    if pair:
        ctx['scan_comparison']=dict(source=prepared.scan['sha256'],restored=prepared.record['restored'],
                                    boxes_1000=pair[1],policy=fingerprint([ai.RESTORED_READING,ai.ONE_PAGE]))
    if checks:
        ctx['plan_checks']=checks
    if captions and captions[0]:
        ctx['dialogue_detail']=dict(detector=dialogue_detail.DETECTOR,xy_1000=captions[0][1])
    if location and location[0]:
        ctx['setting_check']=location[0]
    if provider=='grok':
        ctx['assistant_profile']=ai.grok_transport.profile()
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
    if 'restoration' in ctx:
        import scan_restore
        record=ctx['restoration']
        scan_restore.read_cache(scan,record)
        path=scan_restore.folder(record['key'])/'restored.png'
        item.update(sha256=record['restored'],restoration=record['key'])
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


def supported(row):
    if row['mode']=='oversize':
        import large_native
        return large_native.supported(row['scan']['size'])
    return row['mode'] in ('native','preserve')


def render_planned(job,row,ctx):
    """One native recipe for the shelf and the ZIP batch."""
    if row['mode']=='preserve':
        return None
    if 'prompt_plan' in ctx:
        ai_plan.priority.verify(ctx)
    if 'restoration' in ctx:
        job=local(job,Path('restored',ctx['restoration']['key']))
        job.mkdir(exist_ok=True,parents=True)
    if row['mode']=='oversize':
        import large_native
        return large_native.render(job,row,ctx)
    ensure(row['mode']=='native','Неизвестный режим скана.')
    return render(job,row,ctx)


def defer(base,rows,indices,error,notify,*,group=None):
    if not indices:
        return
    refused=isinstance(error,ai.AnalysisRefused)
    reason='Помощник отказался от обработки.' if refused else str(error)[:240]
    if group:
        reason='Обзор листов '+', '.join(str(i+1) for i in group)+'. '+reason
        if len(group)>1:
            reason+=' Ответ относится ко всей группе.'
    for item in bp.note_attention(base,rows,indices,'refused' if refused else 'uncertain',reason):
        notify('withheld',item)
    ai_memory.rebuild(base)


def produce(base,rows,selected,pending,provider,export,notify,stop,*,plan_only=False,restore='off'):
    """Optionally preflight the identical page plans without acquiring the GPU.

    A draft has the same *textual* memory projection as a committed pair. It
    stays private in Logs and is reused only when the real history matches.
    """
    ai.check_provider(provider)
    ensure(restore in ('off','auto','moss-v2') and not (restore!='off' and plan_only),
           'Восстановление доступно только при сборке пары.')
    cfg=ai.settings()
    label=ai.LABELS[provider]
    for i in selected:
        row=rows[i]
        ensure(supported(row),'Слишком большой скан. Разрешение не менялось.')
        ensure(digest(local(bp.ROOT/'input',Path(row['scan']['file'])))==row['scan']['sha256'],
               'Изменился исходник. Обновите список.')
    prepared={}
    if restore!='off':
        ensure(not set(selected).intersection(bp.attention(base,rows)),'Проверьте пропущенные страницы.')
        prepared=scan_advice.prepare(base,rows,selected,pending,notify,stop,mode=restore)
        if stop():
            return True
    reading=fingerprint([ai.RESTORED_READING,ai.ONE_PAGE,digest(Path(scan_advice.__file__))])
    views={str(i+1):fingerprint([page.key(),reading])
           for i,page in prepared.items() if page.record['changed']}
    key=fingerprint(dict(book=base.name,provider=provider,rows=[rows[j] for j in selected],views=views,
                         total=len(rows),policy=ai.contract('page'),overview=ai.contract('overview'),zones=ZONE_NOTE,
                         shorten=ai.contract('shorten'),
                         check=ai.contract('check_plan'),profile=ai.grok_transport.profile() if provider=='grok' else {},
                         setting=ai.contract('source_scene') if provider=='grok' else {},
                         reader=digest(Path(__file__)),details=dialogue_detail.available(bp.ROOT,provider),
                         implementation=[digest(Path(m.__file__)) for m in
                                         (ai_plan,ai_memory,ai_plan.direction,ai_plan.priority,ai_plan.moss_hex,
                                          book_context,plan_check,dialogue_detail)]))
    job=local(release.ROOT/'Logs',Path('manga-ai',key))
    job.mkdir(exist_ok=True,parents=True)
    size=cfg['overview_group']
    with release.lock(job):
        eligible=list(selected)
        outline=book_context.best(base,rows=rows,selected=selected,views=views)
        if outline:
            overviews=outline['sections']
            notify('message','Продолжаю с сохранённым обзором этой книги.')
        else:
            overviews=[]
            known=ai_memory.snapshot(base)
            known['pages']=[p for p in known['pages'] if 1<=p['number']<=len(rows)
                            and rows[p['number']-1]['scan']['sha256']==p['scan']]
            if (known.get('outline',{}).get('sources')!=book_context.sources(rows) or
                known.get('outline',{}).get('restored_views',{})!=views):
                known.pop('outline',None)
            for start,group in ai_plan.overview_groups(selected,size,views):
                if stop():
                    return True
                notify('message',f'{label} · обзор {start+1}–{start+len(group)} из {len(selected)}')
                def overview():
                    data=ai_plan.group_data(rows,selected,group,overviews,known)
                    images=ai_plan.overview_images(rows,group,data,prepared)
                    return ai.ask(provider,'overview',data,images)
                try:
                    result=cached(job/f'overview-{start}.json',overview)
                except (ai.AnalysisRefused,ai.AnalysisUncertain) as error:
                    # The group answer does not identify a single page. Never
                    # retry it as smaller requests or overwrite published pairs.
                    defer(base,rows,[i for i in group if i in pending],error,notify,group=group)
                    eligible=[i for i in eligible if i not in group]
                    continue
                ai.validate(result,ai.SCHEMAS['overview'])
                overviews.append(dict(numbers=[i+1 for i in group],**result))
            if len(eligible)==len(selected):
                outline=book_context.save(base,rows,selected,overviews,provider,views=views)
            else:
                # Do not publish a partial outline as a reading of the whole book.
                overviews=[]
                outline=None
        ai_memory.rebuild(base)
        staged=bp.catalog(base) if plan_only else None
        if not plan_only:
            from sync_shelf import Profile
            profile=Profile(base,rows,bp.catalog(base),overviews)
            profile.save()
        for i in pending:
            if i not in eligible:
                continue
            if stop():
                return True
            subject='скан и восстановление' if str(i+1) in views else 'панели, персонажи и палитра'
            notify('message',f'{label} · {subject} · лист {i+1}')
            # Include text from previous pairs of this book only if their originals still match.
            rec=ai_memory.snapshot(base,pages=staged)
            rec['pages']=[p for p in rec['pages'] if 1<=p['number']<=len(rows)
                          and rows[p['number']-1]['scan']['sha256']==p['scan']]
            if outline:
                rec['outline']=outline
            else:
                rec.pop('outline',None)
            rec.pop('palette_index',None)
            rec.pop('name_index',None)
            plan=job/f'plan-{i+1}-{fingerprint(rec)}.json'
            try:
                ctx=cached(plan,lambda:describe(rows,i,eligible,overviews,rec,provider,prepared=prepared.get(i)))
            except (ai.AnalysisRefused,ai.AnalysisUncertain) as error:
                defer(base,rows,[i],error,notify)
                eligible.remove(i)
                # The joint overview may have incorporated the withheld scan, even
                # in later sections. Continue from verified per-page facts only.
                overviews=[]
                outline=None
                continue
            ai.validate(ctx['analysis'],ai.SCHEMAS['page'])
            ai_plan.priority.verify(ctx)
            ensure(ctx['provider']==provider and ctx['policy']==fingerprint(ai.contract('page'))
                   and ctx['analysis']['status']=='ok','План не соответствует выбранному помощнику или правилам.')
            if stop():
                return True
            mode=rows[i]['mode']
            if staged is not None:
                scan=rows[i]['scan']
                staged.append(dict(name=scan['name'],scan=scan,context=ctx,cover=mode=='preserve'))
                staged.sort(key=lambda p:p['scan']['position'])
                continue
            profile.before_render(i,ctx)
            if mode!='preserve':
                if restore!='off':
                    record=prepared[i].record
                    if record['changed']:
                        ensure(ctx.get('scan_comparison',{}).get('restored')==record['restored'],
                               'План не соответствует восстановленному скану.')
                    ctx['restoration']=record
                method='по частям без уменьшения' if mode=='oversize' else 'в исходном размере'
                notify('message',f'MOSS · цвет {method} · лист {i+1}')
            raw=render_planned(job,rows[i],ctx)
            notify('message',f'Собираю Original и Remake · лист {i+1}')
            export(i,raw,ctx)
    return False
