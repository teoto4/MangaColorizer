"""Convert the shared vision response into the existing checked MOSS instructions."""
from pathlib import Path
import re
from PIL import Image

import book_pairs as bp
import ai_memory
import book_context as context
import manga_ai as ai
import solace
import moss_priority as priority
import moss_hex
import moss_story_direction as direction
from mip.cloth_book import ensure
from mip.runtime import fingerprint,local
from moss_story_probe import instruction


def source(row):
    scan=row['scan']
    data=local(bp.ROOT/'input',Path(scan['file'])).read_bytes()
    ensure(bp.sha(data)==scan['sha256'],'Скан изменён. Обновите список страниц.')
    return Image.fromarray(bp.pixels(data,'RGB',scan['size']))


def overview_groups(selected,limit,views=None):
    """Bound the number of attachments, keeping each original with its comparison."""
    capacity=min(ai.MAX_IMAGES,limit)
    ensure(capacity>=2,'Обзор должен вмещать пару сканов.')
    start=used=0
    for pos,i in enumerate(selected):
        cost=2 if views and str(i+1) in views else 1
        if used+cost>capacity:
            yield start,selected[start:pos]
            start,used=pos,0
        used+=cost
    if used:
        yield start,selected[start:]


def overview_images(rows,group,data,prepared=None):
    images=[]
    labels=[]
    restored=[]
    for i in group:
        images.append(source(rows[i]))
        labels.append(f'PAGE {i+1}: original')
        page=prepared.get(i) if prepared else None
        if page and page.record['changed']:
            reference=page.comparison()[0]
            ensure(reference.size==images[-1].size,'Нарушена геометрия сканов в обзоре.')
            images.append(reference)
            labels.append(f'PAGE {i+1}: aligned reference only')
            restored.append(i+1)
    data['images']=labels
    if restored:
        data['restored_pages']=restored
    return images


def group_data(rows,selected,group,previous,record=None):
    data=dict(order=[i+1 for i in group],selected_count=len(selected),total=len(rows),
                color_originals=[i+1 for i in group if rows[i]['mode']=='preserve'],
                previous=previous[-2:])
    if len(previous)>2:
        # The opening can be many groups away. Keep it even before
        # individual page readings exist, e.g. on a first desktop run.
        early=previous[:-2]
        cast={}
        counts={}
        for section in early:
            for c in section['cast']:
                who=context.key(c['owner'])
                if not who or who=='scene':
                    continue
                counts[who]=counts.get(who,0)+1
                cast.setdefault(who,dict(owner=c['owner'],first=section['numbers'][0],
                                        traits=c['traits'][:140]))
        if len(early)>12:
            early=[early[round(i*(len(early)-1)/11)] for i in range(12)]
        data['earlier']=dict(
            sections=[dict(numbers=s['numbers'],summary=s['summary'][:220]) for s in early],
            cast=[cast[k] for k in sorted(cast,key=lambda k:-counts[k])[:16]])
    if record and record['pages']:
        data['memory']=ai_memory.compact(record,group[0]+1)
    return data


def subject(text):
    return ' '.join(direction.wording(text).replace('_',' ').split())


def visible_tone(raw,previous,existing,cover,part):
    """Keep earlier resolved colour even if the adviser returned 'same'."""
    known=existing or previous
    missing=context.key(raw['tone']) in {'','same','same as before','unchanged','previous',
                                        'unknown','unsure','none','n/a','auto'}
    if known and (existing or not cover or missing):
        return subject(known['tone']),False
    if not missing:
        return subject(raw['tone']),cover
    if raw['state'] in direction.HIDDEN:
        # The wardrobe validator also visits hidden records. This placeholder
        # never enters an observation or sets the first visible swatch.
        return 'unseen',False
    if raw['kind']=='fluid' or (raw['kind']=='prop' and part in {'feces','faeces','excrement'}):
        proposal={'urine':'pale straw','feces':'earth brown','faeces':'earth brown',
                  'excrement':'earth brown','semen':'milky white'}.get(part)
        if proposal:
            return proposal,False
    raise ValueError('Укажи конкретный базовый цвет для '+part+'. При отсутствии образца '
                     'предложи оттенок по видимой поверхности, без догадки о скрытом.')


def compact_prompt(page,swatches):
    # Include every visible material and address. Full observations remain in the receipt.
    lines=[]
    for frame in page['frames']:
        items=[]
        for o in frame['objects']:
            if o['state'] in direction.HIDDEN:
                continue
            spec=swatches[o['ref']]
            owner=spec['owner']
            who='' if owner=='scene' or o['state']=='detached' else owner+' '
            mode=direction.LABELS.get(o['state'],'')
            if o.get('bare'):
                mode='bare'
            items.append(' '.join(t for t in (who+spec['name'],spec['tone'],mode,o['at'].rstrip('.')) if t))
        if items:
            lines.append(frame['where']+', '+', '.join(items)+'.')
    text=dict(palette='Preserve ink and text.',story=' '.join([page['scene'],*lines]))
    return instruction(text,'C')[0]


def prompt_for(page,compiled,swatches,observations,scoped,budget,addresses=None,variant='A'):
    """Keep both lossless formats. Only trade optional clauses when neither fits."""
    priority.classify(observations,page['scene'])
    if variant=='B':
        if addresses is not None:
            priority.shorten(observations,addresses)
        return moss_hex.fit(page,observations)
    all_sent=['present']*len(observations)
    if not scoped:
        try:
            return instruction(compiled,'C')[0],all_sent,'original'
        except ValueError:
            pass
    try:
        return compact_prompt(page,swatches),all_sent,'compact'
    except ValueError:
        return priority.reduce_prompt(page,observations,budget,addresses)


def compile_page(answer,memory,last,cover_present,*,budget=1024,addresses=None,variant='A'):
    ensure(variant in ('A','B'),'Неизвестный формат палитры MOSS.')
    ensure(type(budget) is int and 1024<=budget<=1780,'Недопустимый размер инструкции.')
    frames=[]
    tokens={}
    # A provider may change casing or replace spaces with underscores.
    # Keep the wardrobe spelling across pages just like the palette key.
    # These are exact normalised IDs, never name or appearance guesses.
    owners={}
    timelines={}
    for record in last or {}:
        timelines.setdefault(context.key(record[0]),record[0])
        if len(record)==3:
            owners.setdefault(context.key(record[1]),record[1])
    for sample in memory['base_tones']:
        who=sample['owner']
        owners.setdefault(context.key(who),who)
    swatches={}
    visible_refs=set()
    seen=set()
    prior={(context.key(s['owner']),context.key(s['part']),s['kind']):s
           for s in memory['base_tones']}
    substances={context.substance_key(s['owner'],s['part'],s['kind'],s['timeline']):s
                for s in memory.get('substance_tones',[])}
    places={(context.key(s['location']),context.key(s['part']),s['kind']):s
            for s in memory.get('locations',[])}
    scene_parts={}
    garment_zones={}
    for frame in answer['frames']:
        for raw in frame['objects']:
            if raw['kind']=='garment':
                key=(context.key(subject(raw['owner'])),context.key(subject(raw['part'])))
                garment_zones.setdefault(key,set()).add(raw['zone'])
    observations=[]
    summaries=[]
    for j,frame in enumerate(answer['frames'],1):
        objects=[]
        where=subject(frame['where'])
        timeline=timelines.setdefault(context.key(frame['timeline']),subject(frame['timeline']))
        location=context.place(frame)
        fixtures={context.key(text) for text in frame.get('fixtures',[])}
        summaries.append(where+' — '+direction.wording(frame['action']))
        for raw in frame['objects']:
            owner,part=subject(raw['owner']),subject(raw['part'])
            kind=raw['kind']
            key=(context.key(owner),context.key(part),kind)
            if key[0]=='scene':
                owner='scene'
            elif key[0] in owners:
                owner=subject(owners[key[0]])
            ensure(len(owner)<=60 and len(part)<=72,'Сократите названия объектов.')
            owner=tokens.setdefault(owner.casefold(),owner)
            ref='.'.join(key)
            fixed=bool(owner=='scene' and location and kind=='prop' and key[1] in fixtures
                       and raw['state'] in ('visible','partial'))
            ephemeral=context.temporary(kind,part)
            if ephemeral:
                fixed=False
                if (kind=='fluid' and key[1] in context.AMBIGUOUS_FLUIDS
                        and raw['state'] not in direction.HIDDEN and
                        set(context.key(raw['tone']).split()) & {'yellow','gold','golden','ochre','amber','brown','straw'}):
                    raise ValueError('Уточни состав по источнику и репликам. Если он неизвестен, оставь нейтральные блики.')
            if owner=='scene' or ephemeral:
                # The same noun can appear in separate rooms in one panel sequence.
                ref+='@'+str(j)
            visible=raw['state'] not in direction.HIDDEN
            previous=prior.get(key) if owner!='scene' and not ephemeral else None
            trace=context.substance_key(owner,part,kind,timeline) if ephemeral and visible else None
            if trace:
                previous=substances.get(trace)
            if fixed:
                place_key=(context.key(location),key[1],kind)
                previous=places.get(place_key)
            existing=swatches.get(ref) if ref in visible_refs else None
            tone,sampled=visible_tone(raw,previous,existing,
                                      bool(raw['cover'] and cover_present and owner!='scene'),key[1])
            spec=dict(owner=owner,kind=kind,name=part,tone=tone)
            if visible and variant=='B':
                known=existing or previous or {}
                code=known.get('rgb') or raw.get('rgb','').strip()
                if re.fullmatch('[a-fA-F0-9]{6}',code):
                    code='#'+code
                ensure(moss_hex.valid(code),'Для '+owner+' '+part+' требуется базовый rgb в формате #RRGGBB.')
                spec['rgb']=code.upper()
                if known.get('rgb'):
                    # The swatch and its label must always come from the same observation.
                    tone=spec['tone']=known['tone']
                    sampled=False
            if kind=='garment':
                zones=garment_zones[key[:2]]
                # Only a view of the whole garment can link two differently cropped views.
                whole='both' in zones and zones<={'both','upper','lower'}
                ensure(len(zones)==1 or whole,'У одной вещи разные зоны. Разделите наряды.')
                spec['zone']='both' if whole else raw['zone']
            if sampled:
                spec['cover']=dict(owner=owner,where='color original',evidence=raw['cover'])
            if trace and (sampled or not previous):
                substances[trace]=dict(tone=tone,source='cover' if sampled else 'proposed')
            if fixed:
                places.setdefault(place_key,dict(tone=tone,source='proposed'))
            if 'rgb' in spec and trace:
                substances[trace]=dict(substances[trace],rgb=spec['rgb'])
            if 'rgb' in spec and fixed:
                places[place_key]=dict(places[place_key],rgb=spec['rgb'])
            if visible and (owner=='scene' or ephemeral):
                scene_parts.setdefault(key,set()).add(tone)
            if ref not in swatches or (visible and ref not in visible_refs):
                swatches[ref]=spec
            spec=swatches[ref]
            obj=dict(ref=ref,at=raw['at'],state=raw['state'],evidence=raw['evidence'])
            if kind=='garment' and raw['zone']!=spec['zone']:
                obj['visible_zone']=raw['zone']
            for k in ('bare','return_basis','change'):
                if raw[k]:
                    obj[k]=raw[k]
            objects.append(obj)
            if visible:
                visible_refs.add(ref)
                seen.add(kind)
                observations.append(dict(owner=owner,part=spec['name'],kind=kind,tone=spec['tone'],
                    panel=j,timeline=timeline,state=obj['state'],at=obj['at'],
                    focus=raw.get('focus',''),bare=raw['bare'],return_basis=raw['return_basis'],
                    evidence=obj['evidence'],location=location,fixed=fixed,zone=raw['zone'],
                    place_evidence=frame.get('place_evidence','')[:200] if location else '',
                    prior_number=(previous or {}).get('number') if not spec.get('cover') else None,
                    source='cover' if spec.get('cover') else
                    (previous or {}).get('source','proposed')))
                if context.key(raw['tone'])!=context.key(spec['tone']):
                    observations[-1]['requested_tone']=raw['tone'].strip()
                if 'rgb' in spec:
                    observations[-1]['rgb']=spec['rgb']
                    if raw.get('rgb','').upper()!=spec['rgb']:
                        observations[-1]['requested_rgb']=raw.get('rgb','')
        frames.append(dict(id='P'+str(j),where=where,action=frame['action'],
                           timeline=timeline,objects=objects))
    ensure(bool(frames) and bool(observations),'Нет видимых объектов для цветовой инструкции.')
    page=dict(scene=direction.wording(answer['scene']),frames=frames,
              review={kind:('visible' if kind in seen else 'none') for kind in direction.KINDS})
    plan=dict(owners={v:v for v in tokens.values()},swatches=swatches)
    compiled,state=direction.render(plan,page,last,check_length=False)
    # Never present multiple colours of a location-dependent material as a global palette.
    scoped=any(len(tones)>1 for tones in scene_parts.values())
    prompt,status,mode=prompt_for(page,compiled,swatches,observations,scoped,budget,addresses,variant)
    if variant=='B':
        budget=moss_hex.MAX_CHARS
    log=priority.receipt(page['scene'],observations,budget,prompt,status,mode)
    if variant=='B':
        log.update(variant='B',tokens=moss_hex.check(prompt),token_limit=moss_hex.MAX_TOKENS)
    ctx=dict(synopsis=direction.wording(answer['synopsis']),panels='\n'.join(summaries),
                story=compiled['story'],palette=compiled['palette'],observations=observations,
                uncertain=answer['uncertain'],prompt=prompt,prompt_plan=log,format=direction.VERSION,
                wardrobe=[[list(k),v] for k,v in sorted(state.items())])
    priority.verify(ctx)
    return ctx,state


def achromatic(observations):
    neutral={'black','gray','grey','white','dark','light','pale','mid','deep','neutral',
             'charcoal','silver','medium','soft','shiny','transparent','clear','ivory'}
    return bool(observations) and all(set(re.findall('[a-z]+',o['tone'].lower()))<=neutral
                                      for o in observations)


def page_reading(answer,observations):
    """Keep only named people tied to a visible owner and a specific text panel."""
    owners={context.key(o['owner']):o['owner'] for o in observations if o['owner']!='scene'}
    names=[]
    for rec in answer.get('names',[]):
        owner=owners.get(context.key(rec['owner']))
        name,quote,evidence=(' '.join(rec[k].split()) for k in ('name','quote','evidence'))
        if (not owner or not 1<=rec['panel']<=len(answer['frames']) or
                not name or not name[0].isalpha() or len(name)>70 or not quote or not evidence):
            continue
        names.append(dict(owner=owner,name=name,panel=rec['panel'],quote=quote[:160],
                          evidence=evidence[:240]))
    return dict(names=names,event=' '.join(answer.get('event','').split())[:240])


def address_conflicts(names,people):
    """A prior reading is evidence, not proof. Never move an owner or a colour by name."""
    known={context.key(p['name']).replace('ё','е'):p for p in people}
    out=[]
    for r in names:
        prior=known.get(context.key(r['name']).replace('ё','е'))
        if prior and context.key(r['owner'])!=context.key(prior['owner']):
            out.append(dict(name=r['name'],panel=r['panel'],candidate=r['owner'],
                            earlier=prior['owner'],source=prior['number']))
    return out


ADDRESS_REVIEW=(
    'В address_check указано расхождение имени с предыдущим чтением. Проверь каждое '
    'обращение отдельно. Найди, кому в памяти уже принадлежит это имя, и сверь его '
    'приметы с рисунком. Имя в обращении обычно обозначает адресата. По хвосту пузыря, '
    'ответу и смене реплик установи говорящего и того, кому он говорит. Проверь их роли '
    'ещё по одной реплике или другому кадру. Если чтение противоречит прежней записи, '
    'укажи конкретное свидетельство или оставь спорную роль неопределённой в uncertain. '
    'При сомнении пропусти спорное имя в names. Не объединяй тёзок. Согласуй вывод '
    'о лицах с пересказом, event, действиями и владельцами предметов. Не переноси '
    'палитру на другого человека по имени.')


def analyze(rows,index,selected,overview,record,provider,ask=None):
    """The first image is always the target. Neighbours are separate native scans."""
    ask=ask or ai.ask
    number=index+1
    variant=ai.settings().get('moss_palette','B')
    group=next((x for x in overview if number in x['numbers']),{})
    memory=ai_memory.compact(record,number,cast=group.get('cast',()))
    # The transport is bounded. The local resolver can check all verified occurrences.
    full=context.palette(record['pages'],number)
    earlier=[p for p in record['pages'] if p['number']<number]
    state={tuple(k):v for k,v in max(earlier,key=lambda p:p['number'],default={}).get('wardrobe',[])}
    cast={}
    for section in [group,*overview]:
        if not section:
            continue
        for c in section['cast']:
            cast.setdefault(c['owner'],c)
    # Long books retain the opening, the surrounding sequence and the ending.
    focus=overview.index(group) if group else 0
    story=overview if len(overview)<=12 else [
        overview[j] for j in sorted({0,len(overview)-1,*range(max(0,focus-5),min(len(overview),focus+5))})]
    data=dict(number=number,images=['current original'],memory=memory,
              previous_solace=solace.previous(earlier),
              overview={k:group[k] for k in ('summary','continuity') if k in group},
              story=[dict(numbers=s['numbers'],summary=s['summary'][:380]) for s in story],cast=list(cast.values())[:20],
              wardrobe=[(list(k),v) for k,v in state.items()][-28:])
    images=[source(rows[index])]
    cover=next((i for i in selected if rows[i]['mode']=='preserve'),None)
    order=[index-1,index+1,cover]
    for j in dict.fromkeys(order):
        if j in selected and j!=index:
            im=source(rows[j])
            data['images'].append(('color original ' if rows[j]['mode']=='preserve' else 'context ')+str(j+1))
            images.append(im)
    shorter=None
    for attempt in range(2):
        if shorter is None:
            answer=dict(ask(provider,'page',data,images))
            choice=solace.decision(answer.pop('solace',None))
            addresses=None
        else:
            # Keep the first validated answer intact. Never reassign a person,
            # remove an object or re-pick a colour just to meet a text limit.
            revision=ask(provider,'shorten',shorter,images[:1])
            addresses=revision['addresses']
        try:
            ctx,_=compile_page(answer,full,state,cover is not None,addresses=addresses,variant=variant)
        except ValueError as err:
            if attempt:
                raise ValueError(f'Лист {number}. Не удалось собрать проверенный план. {str(err)[:135]}') from err
            if isinstance(err,priority.AddressOverflow):
                if not err.request['addresses']:
                    raise ValueError(f'Лист {number}. Превышен лимит MOSS даже без адресов.') from err
                shorter=err.request
                continue
            data['review']=('Проверка отклонила черновик. Уточни только видимое. Сохрани кадры, '
                            'объекты, имена и ключи палитры. Сжимай фразы, не смысл. '+str(err)[:220])
            continue
        if (not attempt and cover is None and not memory['base_tones']
                and achromatic(ctx['observations'])):
            data['review']=('Весь план получился серым. Выбери для основного предмета конкретный '
                'насыщенный цвет, а для разных материалов окружения согласованные оттенки. '
                'Отсутствие обложки разрешает творческий выбор. В tone запиши цвет, а не яркость. '
                'В scene укажи действие без названий цветов. Сохрани форму и детали.')
            continue
        ctx.update(page_reading(answer,ctx['observations']))
        disputes=address_conflicts(ctx['names'],memory['people'])
        if disputes and not attempt:
            # Share the existing retry budget with validation. Only re-read
            # the plan, before any pixels have been rendered.
            data['address_check']=disputes[:8]
            data['review']=ADDRESS_REVIEW
            continue
        earlier=data.get('address_check',[])
        if earlier or disputes:
            resolved={(context.key(r['name']).replace('ё','е'),context.key(r['owner']))
                      for r in ctx['names']}
            pending=[r for r in earlier if
                     (context.key(r['name']).replace('ё','е'),context.key(r['earlier'])) not in resolved]
            ctx['name_check']=dict(rechecked=bool(earlier),initial=earlier,
                                   unresolved=disputes+[r for r in pending if r not in disputes])
        # An explicit trace to the original naming panel is separate from the
        # model's prose. Reusing the ID is not a new independent observation.
        visible={context.key(o['owner']) for o in ctx['observations']}
        supplied={context.key(m['owner']) for m in ctx['names']}
        ctx['linked_people']=[p for p in memory['people']
                              if context.key(p['owner']) in visible-supplied]
        ctx.update(provider=provider,policy=fingerprint(ai.contract('page')),analysis=answer,
                   overview=group.get('summary',''))
        if choice:
            ctx['solace']=choice
        return ctx
