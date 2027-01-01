"""Audit verified reading pairs. No renderer, source updates or fallback provider."""
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parent))
import book_pairs as bp
import ai_memory
import book_context
import manga_ai as ai
import peer_color
from mip import fix_patch, ink_color, ink_guard, quality_patch
from mip.cloth_book import child, ensure
from mip.runtime import fingerprint

VERSION = 'reading-audit/1'


def words(text):
    return ' '.join(re.findall(r'[\w]+',text.casefold().replace('_',' ')))


def contains(text,term):
    key = words(term)
    return bool(key and (' '+key+' ') in text)


def coverage(context):
    """Audit the actual prompt, not the longer story saved beside it.

    A missing literal address is a compression signal, not a finding of a visible error.
    """
    prompt = context.get('prompt','')
    text = ' '+words(prompt)+' '
    phrases = [' '+words(p)+' ' for p in re.split(r'[.,;\n]',prompt)]
    frames = context.get('analysis',{}).get('frames',[])
    plan=context.get('prompt_plan',{})
    indexed=bool(plan and plan.get('digest')==fingerprint(
        [plan.get('scene'),context.get('observations',[]),prompt]))
    rows = []
    for i,obs in enumerate(context.get('observations',[])):
        panel = obs['panel']
        part = obs['part']
        tone = obs['tone']
        where = frames[panel-1]['where'] if 0 < panel <= len(frames) else ''
        address = obs.get('at','')
        # A compact string can group several features under one tone.
        has_pair = indexed or any(contains(p,part) and contains(p,tone) for p in phrases)
        if not prompt:
            status = 'no_prompt'
        elif indexed:
            # Per-occurrence decisions distinguish two panels with the same
            # words. A hit elsewhere must not hide an omitted assignment.
            status = obs['delivery']
        elif not contains(text,part):
            status = 'part_absent'
        elif not contains(text,tone):
            status = 'tone_absent'
        elif not has_pair:
            status = 'check_binding'
        elif address and not contains(text,address):
            status = 'short_address'
        else:
            status = 'present'
        row=dict(index=i,panel=panel,where=where,owner=obs['owner'],part=part,
                 tone=tone,at=address,status=status)
        if indexed:
            row.update(priority=obs['priority'],required=obs['required'])
            for key in ('rgb','requested_rgb'):
                if key in obs:
                    row[key]=obs[key]
            if 'requested_tone' in obs:
                row['requested_tone']=obs['requested_tone']
            if 'moss_at' in obs:
                row['moss_at']=obs['moss_at']
        rows.append(row)
    return rows


def layers(base,item):
    """Validate all inputs, including the translation, before using their geometry."""
    name = item['name']
    ensure(bp.read_page(base,name)==item,'Запись страницы изменилась.')
    scan = item['scan']
    shape = scan['size']
    source = {'file':'input/'+scan['file'],'sha256':scan['sha256']}
    gray = bp.pixels(bp.read_ref(source,('input',)),'L',shape)
    if 'restoration' in item['context']:
        gray = bp.pixels(bp.restored_path(base,name).read_bytes(),'L',shape)
    rgb = {v:bp.pixels(child(child(base,v),name+'.png').read_bytes(),'RGB',shape) for v in bp.VIEWS}
    guard = bp.pixels(child(child(base,'.pages'),name+'.png').read_bytes(),'L',shape)>0
    protect = np.zeros_like(guard)
    if item.get('translation_mask'):
        protect |= bp.pixels(bp.read_ref(item['translation_mask']),'L',shape)>0
        ensure(np.array_equal(rgb['Original'][protect],rgb['Remake'][protect]),'Не совпадает слой перевода.')
    if item.get('guard_input'):
        doc = json.loads(bp.read_ref(item['guard_input']))
        ensure(doc['source']==scan['sha256'] and doc['raw']==item['raw']['sha256'],'Чужая разметка текста.')
        ensure(np.array_equal(bp.text_mask(gray.shape,doc['lines'],doc['bars'])|protect,guard),
               'Маска не соответствует разметке.')
        protect |= bp.text_mask(gray.shape,[],doc['bars'])
    ensure(not np.any(protect & ~guard),'Защита не покрывает обязательные зоны.')
    return gray,rgb,guard,protect


def recover_print(item,gray,rgb,guard,locked):
    current = rgb['Original']
    empty = np.zeros_like(guard)
    def unchanged(reason):
        return current,empty,dict(version=ink_guard.VERSION,changed=0,regions=[],reason=reason)
    if (item.get('cover') or item.get('raw_size')!=item['scan']['size']
            or item.get('algorithm')!=ink_color.VERSION):
        return unchanged('incompatible')
    check = guard & ~locked & (gray >= 83) & (np.ptp(rgb['Remake'],axis=2) >= 13)
    if check.sum()<24:
        return unchanged('neutral')
    raw = bp.pixels(bp.read_ref(item['raw']),'RGB',item['scan']['size'])
    candidate,_,alignment = ink_color.transfer(gray,raw,locked)
    if alignment['aligned']!=item['alignment']['aligned']:
        return unchanged('registration')
    return ink_guard.restore(gray,current,candidate,guard,locked)


def neighbours(pages,item):
    index = item['scan']['position']
    return [p for p in pages if abs(p['scan']['position']-index)==1 and
            p['scan']['book']==item['scan']['book'] and p.get('edition')==item.get('edition')]


def strip(base,peers):
    scans = []
    for p in peers:
        ensure(bp.read_page(base,p['name'])==p,'Не подтверждён соседний лист.')
        path = child(child(base,'Remake'),p['name']+'.png')
        with Image.open(path) as src:
            im = src.convert('RGB')
        scans.append(im)
    if len(scans)==1:
        return scans[0]
    contact = Image.new('RGB',(sum(t.width for t in scans),max(t.height for t in scans)),'white')
    offset = 0
    for im in scans:
        contact.paste(im,(offset,0))
        offset += im.width
    return contact


def description(item,memory,peers):
    from ai_color import wardrobe_window
    ctx = item['context']
    num = item['scan']['position']+1
    observations = ctx.get('observations',[])
    present = coverage(ctx)
    objects = []
    for o,c in zip(observations,present):
        d = {k:o[k] for k in ('owner','part','kind','tone','state','at','panel','timeline',
                                'prior_number','priority','focus','bare','moss_at','rgb') if k in o}
        d['evidence'] = o.get('evidence','')[:170]
        d['prompt'] = c['status']
        objects.append(d)
    revisit = [dict(panel=o['panel'],part=o['part'],at=o['at'],reason='определить материал по действию и тексту')
               for o in observations if o['kind']=='fluid' and
               book_context.key(o['part']) in book_context.AMBIGUOUS_FLUIDS]
    return dict(number=num,peers=[p['scan']['position']+1 for p in peers],material_checks=revisit,
                memory=ai_memory.compact(memory,num,review=True),observations=objects,
                synopsis=ctx.get('synopsis',''),frames=ctx.get('panels',''),
                uncertain=ctx.get('uncertain',''),moss=ctx.get('prompt',''),
                prior_wardrobe=wardrobe_window(memory,num,observations,limit=30))


def inspect(base,item,pages,memory,provider,cache,gray,rgb):
    """Opt-in visual check. The cache is separate from signed page receipts."""
    ai.check_provider(provider)
    ensure(not item['cover'] and item['scan']['position'] not in bp.attention(base),
           'Страница не подлежит проверке.')
    peers = neighbours(pages,item)
    data = description(item,memory,peers)
    request = fingerprint(dict(task=ai.contract('inspect'),provider=provider,data=data,
                               image=[item['scan']['sha256'],bp.sha(rgb['Original'].tobytes()),item['Remake'],
                                      *[p['Remake'] for p in peers]]))
    path = child(cache,request+'.json')
    if path.exists():
        doc = json.loads(path.read_bytes())
        ensure(doc['request']==request and doc['digest']==fingerprint(doc['reply']),'Повреждена запись проверки.')
        answer = doc['reply']
        if answer.get('status')=='refused':
            raise ai.AnalysisRefused('Помощник отказался от проверки.')
    else:
        imgs = [Image.fromarray(gray),Image.fromarray(rgb['Original']),Image.fromarray(rgb['Remake'])]
        if peers:
            imgs.append(strip(base,peers))
        try:
            answer = ai.ask(provider,'inspect',data,imgs)
        except ai.AnalysisRefused:
            answer = {'status':'refused'}
        bp.exclusive(path,bp.serialize(dict(request=request,provider=provider,reply=answer,digest=fingerprint(answer))))
        if answer.get('status')=='refused':
            raise ai.AnalysisRefused('Помощник отказался от проверки.')
    ai.validate(answer,ai.SCHEMAS['inspect'])
    ensure(answer['status']=='ok','Нет подтверждённого разбора.')
    return dict(provider=provider,request=request,**answer)


def verify_patch(provider,cache,gray,current,proposed,item,note,proof,reference=None):
    """A second independent read sees both the boundary and the intact page."""
    l,t,r,b = proof['box']
    pad = max(60,round(max(b-t,r-l)*.65))
    sl = np.s_[max(0,t-pad):b+pad,max(0,l-pad):r+pad]
    imgs = [Image.fromarray(p) for p in (gray[sl],current[sl],proposed[sl],current)]
    data = dict(panel=note['panel'],owner=note['owner'],part=note['part'],location=note['location'],
                view=proof['view'],summary=item['context'].get('synopsis','')[:500])
    if reference:
        # Show the actual colour witness to the veto pass. A repeated error on
        # the same sheet is not a trusted palette for a recurring object.
        n=reference['number']
        ensure(abs(n-item['scan']['position']-1)==1,'Сверьте соседний лист.')
        base=bp.edition_folder(item['scan']['book'],item.get('edition',''))
        peer=next(p for p in bp.catalog(base) if p['scan']['position']==n-1)
        ensure(fingerprint(peer)==reference['source'] and bp.read_page(base,peer['name'])==peer,
               'Изменился лист с образцом.')
        x,y=reference['point']
        with Image.open(child(base/'Original',peer['name']+'.png')) as im:
            detail=im.convert('RGB').crop((max(0,x-100),max(0,y-100),min(im.width,x+100),min(im.height,y+100)))
        page=imgs[3]
        canvas=Image.new('RGB',(page.width+detail.width+16,max(page.height,detail.height)),'#484848')
        canvas.paste(page)
        canvas.paste(detail,(page.width+16,0))
        imgs[3]=canvas
        data['adjacent_sample']=dict(number=n,tone=reference['tone'],measured=reference['measured'],
                                     placement='Справа вверху от полного листа, отдельно за серым зазором. Соседний кадр для независимой сверки материала и оттенка.')
    key = fingerprint(dict(task=ai.contract('inspect_patch'),provider=provider,data=data,
                           crops=[bp.sha(im.tobytes()) for im in imgs],sizes=[im.size for im in imgs]))
    path = child(cache,key+'.json')
    if path.exists():
        doc = json.loads(path.read_bytes())
        ensure(doc['request']==key and doc['digest']==fingerprint(doc['reply']),'Повреждён ответ проверки.')
        answer = doc['reply']
    else:
        try:
            answer = ai.ask(provider,'inspect_patch',data,imgs)
        except ai.AnalysisRefused:
            answer = {'status':'refused'}
        bp.exclusive(path,bp.serialize(dict(request=key,provider=provider,reply=answer,digest=fingerprint(answer))))
    if answer.get('status')=='refused':
        raise ai.AnalysisRefused('Помощник отказался от проверки.')
    ai.validate(answer,ai.SCHEMAS['inspect_patch'])
    return dict(answer,request=key)


def accepted(decision):
    return all(decision.get(k)==v for k,v in (
        ('status','ok'),('decision','accept'),('bounds','clean'),('material','same')))


def identify(provider,cache,gray,note,proof):
    """Re-read an ambiguous transient without exposing the proposed name or colour."""
    data = {k:note[k] for k in ('point_2d','bbox_2d')}
    l,t,r,b = proof['box']
    pad = max(80,r-l,b-t)
    key = fingerprint([provider,ai.contract('inspect_trace'),data,list(gray.shape),bp.sha(gray.tobytes())])
    path = child(cache,key+'.json')
    if path.exists():
        doc = json.loads(path.read_bytes())
        ensure(doc['request']==key and doc['digest']==fingerprint(doc['reply']),'Повреждён ответ проверки.')
        reply = doc['reply']
    else:
        try:
            reply = ai.ask(provider,'inspect_trace',data,[
                Image.fromarray(gray),Image.fromarray(gray[max(0,t-pad):b+pad,max(0,l-pad):r+pad])])
        except ai.AnalysisRefused:
            reply = {'status':'refused'}
        bp.exclusive(path,bp.serialize(dict(request=key,provider=provider,reply=reply,digest=fingerprint(reply))))
    if reply.get('status')=='refused':
        raise ai.AnalysisRefused('Помощник отказался от проверки.')
    ai.validate(reply,ai.SCHEMAS['inspect_trace'])
    def normalize(s):
        x = words(s)
        return 'feces' if x in ('faeces','feces','excrement','stool','liquid feces') else x
    ensure(reply['status']=='ok' and reply['reason'].strip() and
           normalize(reply['part'])==normalize(note['part']),'Независимый разбор не подтвердил состав.')
    return dict(reply,request=key)


def consistent(note,item,memory,*,peer=None):
    """A proposal cannot silently reassign a person, undress a figure, or override a pin."""
    ensure(note['panel']>0 and note['part'].strip() and note['owner'].strip(),'Не установлена деталь.')
    keys = (words(note['owner']),words(note['part']))
    records = [o for o in item['context'].get('observations',[])
               if o['panel']==note['panel'] and (words(o['owner']),words(o['part']))==keys]
    reclassified = False
    if not records and peer and peer_color.eligible(note) and note['kind'] in ('object','hair','metal'):
        ensure((words(peer['owner']),words(peer['part']))==keys,'Другой предмет на соседнем листе.')
        records=[dict(kind='body' if note['kind']=='hair' else 'prop')]
    if (not records and note['issue']=='material' and note['kind']=='object'
            and keys[1] in {'feces','faeces','excrement','urine','blood','saliva','sweat','tears','semen','water'}):
        records = [o for o in item['context'].get('observations',[])
                   if o['panel']==note['panel'] and words(o['owner'])==keys[0] and o['kind']=='fluid'
                   and book_context.key(o['part']) in book_context.AMBIGUOUS_FLUIDS]
        reclassified = True
    ensure(len(records)==1,'В этом кадре нет однозначной привязки к плану.')
    o = records[0]
    allowed = {'body':('skin','hair','object'),'garment':('clothing',),
               'prop':('object','metal'),'fluid':('object',),'intimate':('skin','object')}
    ensure(note['kind'] in allowed.get(o['kind'],()),'Не совпадает материал.')
    if note['issue']=='wardrobe':
        frames = item['context'].get('analysis',{}).get('frames',[])
        ensure(0<note['panel']<=len(frames),'Не установлен кадр.')
        frame = frames[note['panel']-1]
        # A previous outfit, in either direction, never proves what is here.
        ensure(any((words(v['owner']),words(v['part']))==keys and v['evidence'].strip() and
                   (v['state']=='worn' or v.get('bare') in ('lower','upper','both'))
                   for v in frame['objects']),'Нет явного основания для состояния одежды.')
    for edit in ai_memory.swatches(memory):
        if (words(edit['owner']),words(edit['part']))==keys:
            ensure(edit['color'].casefold()==note['color'].casefold(),'Есть другое закрепление в Fix.')
    return reclassified


def review_materials(item,memory,gray,views,guard,findings,provider,cache,*,peer_lookup=None,locked=None):
    out = dict(views)
    decisions = []
    taken = {v:np.zeros_like(guard) for v in bp.VIEWS}
    for j,note in enumerate(findings[:6]):
        if note['certainty']!='high' or note['issue'] in ('text','composition'):
            decisions.append(dict(finding=j,state='review',why='Нужна проверка формы или уточнение.'))
            continue
        reference=None
        if peer_lookup and peer_color.eligible(note):
            try:
                reference=peer_lookup(note)
            except (ai.AnalysisRefused,ai.Unavailable):
                raise
            except (ValueError,FileNotFoundError) as exc:
                decisions.append(dict(finding=j,state='review',why=str(exc)[:190]))
                continue
        for view in bp.VIEWS:
            if note['view'] not in (view,'both'):
                continue
            row = dict(finding=j,view=view,state='review')
            decisions.append(row)
            try:
                if reference:
                    row['reference']=reference
                reclassified = consistent(note,item,memory,peer=reference)
                under_print=False
                if (locked is not None and view=='Original' and note['issue']=='missed'
                        and not (reference or reclassified) and note['sample_2d']):
                    (x,y),_=fix_patch.anchors(note,gray.shape)
                    under_print=guard[y,x]
                if under_print:
                    proposal,diff,proof=quality_patch.printed_island(views[view],gray,guard,locked,note)
                else:
                    proposal,diff,proof = quality_patch.propose(view,views[view],gray,guard,note,
                                                                reclassified=reclassified,peer=reference)
                    ensure(not (diff & guard).any(),'Пересечение с текстом.')
                ensure(not (diff & taken[view]).any(),'Пересечение с принятой правкой.')
                row['proof'] = proof
                if reclassified:
                    row['identity'] = identify(provider,cache,gray,note,proof)
                answer = verify_patch(provider,cache,gray,views[view],proposal,item,note,proof,reference)
                row.update(verification=answer,why=answer['reason'])
                if accepted(answer):
                    if out[view] is views[view]:
                        out[view] = views[view].copy()
                    out[view][diff] = proposal[diff]
                    taken[view] |= diff
                    row['state'] = 'accepted'
            except (ai.AnalysisRefused,ai.Unavailable):
                raise
            except (ValueError,FileNotFoundError) as e:
                row['why'] = str(e)[:190]
    return out,decisions,taken


def review_page(base,item,pages,memory,provider,cache):
    gray,views,guard,locked = layers(base,item)
    target = dict(views)
    if item['cover']:
        released=np.zeros_like(guard)
        printing=dict(version=ink_guard.VERSION,changed=0,regions=[],reason='colour original')
    else:
        target['Original'],released,printing = recover_print(item,gray,views,guard,locked)
    record = dict(version=VERSION,name=item['name'],scan=item['scan']['sha256'],
                  page=item['scan']['position']+1,source={v:item[v] for v in bp.VIEWS},
                  prompt=coverage(item['context']),printing=printing,decisions=[],
                  vision=dict(status='off'),receipts={})
    changes = {v:np.zeros_like(guard) for v in bp.VIEWS}
    if provider and not item['cover']:
        try:
            answer = inspect(base,item,pages,memory,provider,cache,gray,target)
            record['vision'] = answer
            def lookup(note):
                return peer_color.compare(item,neighbours(pages,item),note,gray,
                                          lambda other:layers(base,other),provider,cache)
            target,record['decisions'],changes = review_materials(
                item,memory,gray,target,guard,answer['findings'],provider,cache,peer_lookup=lookup,locked=locked)
        except ai.AnalysisRefused:
            # Do not publish a repair or retry with a different provider.
            record.update(vision=dict(status='refused'),printing=dict(changed=0,regions=[]))
            target = views
            released = np.zeros_like(guard)
        except ai.Unavailable:
            raise
        except ValueError as exc:
            record['vision'] = dict(status='uncertain',reason=str(exc)[:240])
    changes['Original'] |= released
    for v in bp.VIEWS:
        diff = np.any(target[v]!=views[v],axis=2)
        ensure(np.array_equal(diff,changes[v]) and not (diff & locked).any(),
               'Не подтверждены границы исправления.')
        if v=='Original':
            ensure(ink_guard.respects_print(gray,guard,locked,diff),'Затронута печать.')
        record['receipts'][v] = dict(changed=int(diff.sum()),outside=int((diff & ~changes[v]).sum()),
                                      locked=int((diff & locked).sum()))
    return record,target,changes


def save_page(dest,record,views,masks,base):
    name = record['name']
    for v in bp.VIEWS:
        ref = record['receipts'][v]
        data = (bp._png(views[v]) if ref['changed'] else
                child(child(base,v),name+'.png').read_bytes())
        ensure(ref['changed'] or bp.sha(data)==record['source'][v],'Изменилась версия.')
        diff = bp._png(masks[v].astype('uint8')*255)
        ref.update(sha256=bp.sha(data),mask=bp.sha(diff))
        bp.exclusive(child(child(dest,v),name+'.png'),data)
        bp.exclusive(child(child(child(dest,'Masks'),v),name+'.png'),diff)
    bp.exclusive(child(child(dest,'Cases'),name+'.json'),bp.serialize(
        dict(value=record,sha256=fingerprint(record))))


def load_page(dest,item):
    name = item['name']
    path = child(child(dest,'Cases'),name+'.json')
    if not path.exists():
        return None
    doc = json.loads(path.read_bytes())
    row = doc['value']
    ensure(fingerprint(row)==doc['sha256'] and row['name']==name and
           row['scan']==item['scan']['sha256'],'Изменился отчёт проверки.')
    for v in bp.VIEWS:
        ref = row['receipts'][v]
        ensure(row['source'][v]==item[v] and
               bp.digest(child(child(dest,v),name+'.png'))==ref['sha256'] and
               bp.digest(child(child(child(dest,'Masks'),v),name+'.png'))==ref['mask'],
               'Изменилась проверенная копия.')
    return row


def unresolved_people(item):
    """Keep ambiguous identities visible even if both proposed tones match."""
    ctx=item['context']
    visible={book_context.key(o['owner']) for o in ctx.get('observations',[])}
    return [dict(candidate=a['candidate'],evidence=a['evidence'],proposed=a['match'])
            for check in ctx.get('plan_checks',[]) for a in check['reply']['owners']
            if book_context.key(a['candidate']) in visible]


def needs_review(item,record):
    return (record['vision']['status'] in ('uncertain','refused') or
            any(a['state']=='review' for a in record['decisions']) or
            bool(unresolved_people(item)) or
            bool(item['context'].get('name_check',{}).get('unresolved')) or
            bool(item['context'].get('render',{}).get('review')))


def verify_changes(base,dest,item,record):
    """Re-open exported PNGs. A valid hash alone cannot verify the mask."""
    gray,views,guard,locked=layers(base,item)
    for view in bp.VIEWS:
        def read(parent,mode):
            return bp.pixels(child(child(parent,view),item['name']+'.png').read_bytes(),
                             mode,item['scan']['size'])
        diff=np.any(read(dest,'RGB')!=views[view],axis=2)
        mask=read(child(dest,'Masks'),'L')>0
        ensure(np.array_equal(diff,mask) and not (diff & locked).any() and
               (ink_guard.respects_print(gray,guard,locked,diff) if view=='Original'
                else not (diff & guard).any()) and
               int(diff.sum())==record['receipts'][view]['changed'] and
               (not item['cover'] or not diff.any()),'Нарушена защита рисунка или текста.')


def colour_origins(observations,sources):
    """Only show a link when the recorded source in this selection supports it."""
    def identity(o):
        owner=book_context.key(o['owner'])
        location=book_context.key(o.get('location','')) if owner=='scene' else ''
        return (owner,location,book_context.key(o['part']),o['kind'],o['tone'])
    links={}
    unresolved=0
    for obj in observations:
        n=obj.get('prior_number')
        if not n:
            continue
        signature=identity(obj)
        trace=book_context.substance_key(obj['owner'],obj['part'],obj['kind'],obj.get('timeline',''))
        matches=[o for o in sources.get(n,[]) if identity(o)==signature and
                 (not trace or book_context.key(o.get('timeline',''))==trace[-1])]
        if not matches:
            unresolved+=1
            continue
        item=links.setdefault((n,signature,trace),dict(number=n,owner=obj['owner'],part=obj['part'],
            location=signature[1],tone=obj['tone'],panels=[],
            source_panels=sorted({m['panel'] for m in matches})))
        item['panels'].append(obj['panel'])
    return dict(total=len(observations),prior=sum(len(p['panels']) for p in links.values()),
                links=list(links.values()),unresolved=unresolved)


def report_readings(rows,pages):
    # Page notes are a read-only projection of the selected receipts. Never
    # rewrite the signed audit or attach the rest of the book to a partial run.
    by_name={p['name']:p for p in pages}
    sources=[dict(number=row['page'],names=by_name[row['name']]['context'].get('names',[]),
                  observations=by_name[row['name']]['context'].get('observations',[]))
             for row in rows if row['name'] in by_name]
    index=ai_memory.narrative(sources,max((p['number'] for p in sources),default=0)+1,bounded=False)
    observed={s['number']:s['observations'] for s in sources}
    shown=[]
    for row in rows:
        page=by_name.get(row['name'])
        if page:
            ctx=page['context']
            visible={book_context.key(o['owner']) for o in ctx.get('observations',[])}
            direct=ctx.get('names',[])
            mentioned={book_context.key(p['owner']) for p in direct}
            found=[p for p in index['people'] if book_context.key(p['owner']) in visible-mentioned]
            conflicts=[p for p in index['name_conflicts'] if p['owner'] in visible]
            row=dict(row,reading=dict(provider=ctx.get('provider',''),
                moss=ctx.get('prompt','') if ctx.get('prompt_plan') and not page.get('cover') else '',
                panels=ctx.get('panels','') if ctx.get('prompt_plan') else '',
                prompt_plan=ctx.get('prompt_plan') if not page.get('cover') else None,
                setting=ctx.get('setting_check',{}).get('reading'),
                address=ctx.get('name_check'),
                colours=colour_origins(ctx.get('observations',[]),observed),
                names=direct,linked_people=found,name_conflicts=conflicts,event=ctx.get('event',''),
                synopsis=ctx.get('synopsis',''),uncertain=ctx.get('uncertain',''),
                unresolved=unresolved_people(page)))
        shown.append(row)
    return shown


def publish_report(base,manifest,rows,*,pages=()):
    template = Path(__file__).with_name('book_quality.html').read_text('utf8')
    shown=report_readings(rows,pages)
    data = json.dumps(dict(**manifest,results=shown),ensure_ascii=False).replace('<',r'\u003c')
    code = template.replace('/*RESULT*/null',data).encode('utf8')
    dest=child(child(base,'Quality'),manifest['run'])
    # Keep a browsable report for each run even if a later check uses a subset
    # or only checks text. All links inside it are relative to the book root.
    archive=code.replace(b'<title>',b'<base href="../../"><title>',1)
    reports=((child(dest,'Report.html'),archive),(child(base,'Quality.html'),code))
    for path,_ in reports:
        if path.exists():
            ensure(path.read_bytes().startswith(b'<!doctype html><!-- reading-audit/1 -->'),
                   'Сохранён пользовательский файл '+path.name+'. Освободите имя для отчёта.')
    for path,content in reports:
        bp.atomic(path,content)


def review(base,indices,*,provider=None,notify=lambda *a:None,stop=lambda:False):
    """Reversible audit of the selected published pairs. Network requires explicit opt-in."""
    import story_release
    if provider is not None:
        ai.check_provider(provider)
    selected = set(indices)
    ensure(selected and all(type(i) is int and i>=0 for i in selected),'Выберите готовые листы.')
    forbidden = set(bp.attention(base))
    ensure(not selected.intersection(forbidden),'Нельзя проверять лист с отметкой о пропуске.')
    pages = [p for p in bp.catalog(base) if p['scan']['position'] in selected]
    ensure({p['scan']['position'] for p in pages}==selected and len(pages)==len(selected),
           'Нет одной из выбранных пар.')
    memory = ai_memory.snapshot(base)
    policy = fingerprint([ai.contract(k) for k in ('inspect','inspect_patch','inspect_trace','inspect_peer')]) if provider else ''
    manifest = dict(version=VERSION,book=base.name,provider=provider,policy=policy,
                    patches=[ink_guard.VERSION,quality_patch.VERSION,peer_color.VERSION],
                    sources=[fingerprint(p) for p in pages],memory=fingerprint(memory) if provider else '',
                    total=len(pages),withheld=[v['name'] for v in bp.attention(base).values()])
    if provider=='grok':
        manifest['assistant_profile']=ai.grok_transport.profile()
    tag = fingerprint(manifest)[:20]
    dest = child(child(base,'Quality'),tag)
    dest.mkdir(parents=True,exist_ok=True)
    cache = child(bp.ROOT/'Logs','reading-audit')
    if provider=='grok':
        cache=child(cache,fingerprint(manifest['assistant_profile']))
    manifest['run'] = tag
    done = []
    with story_release.lock(child(base,'Quality')):
        bp.exclusive(child(dest,'run.json'),bp.serialize(manifest))
        for i,p in enumerate(pages):
            if stop():
                break
            notify('message',f'Контроль цвета {i+1}/{len(pages)} · {p["name"]}')
            ensure(bp.read_page(base,p['name'])==p,'Изменилась книга.')
            ensure(bp.digest(bp.local(bp.ROOT/'input',Path(p['scan']['file'])))==p['scan']['sha256'],
                   'Изменился исходник.')
            row = load_page(dest,p)
            if row is None:
                row,views,masks = review_page(base,p,pages,memory,provider,cache)
                save_page(dest,row,views,masks,base)
                row = load_page(dest,p)
            verify_changes(base,dest,p,row)
            done.append(row)
            publish_report(base,manifest,done,pages=pages)
        if len(done)==len(pages):
            pointer=child(child(base,'Quality'),'latest.json')
            by_page={}
            if pointer.exists():
                previous=json.loads(pointer.read_bytes())
                ensure(previous.get('version')=='review-link/1',
                       'Файл latest.json уже занят. Проверка сохранена в отчёте.')
                by_page.update(previous.get('by_page',{}))
                by_page.update({str(i):previous['run'] for i in previous['pages']})
            by_page.update({str(p['scan']['position']):tag for p in pages})
            bp.atomic(pointer,bp.serialize(dict(version='review-link/1',run=tag,by_page=by_page,
                      pages=[p['scan']['position'] for p in pages])))
    return dict(run=tag,total=len(pages),checked=len(done),paused=len(done)<len(pages),
                review_pages=[p['scan']['position']+1 for p,r in zip(pages,done) if needs_review(p,r)],
                adjusted=sum(any(c['changed'] for c in r['receipts'].values()) for r in done),
                patches=sum(x['state']=='accepted' for r in done for x in r['decisions']),
                printed=sum(r['printing']['changed']>0 for r in done),
                uncertain=sum(r['vision']['status'] in ('refused','uncertain') for r in done))


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--book',required=True)
    parser.add_argument('--edition')
    parser.add_argument('--advisor',choices=tuple(ai.LABELS),
                        help='Отдельный разбор рисунка. Codex и Grok получают выбранные листы онлайн.')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    root = bp.current_folder(args.book) if args.edition is None else bp.edition_folder(args.book,args.edition)
    print(review(root,[p['scan']['position'] for p in bp.catalog(root)],provider=args.advisor,
                 notify=lambda event,s:print(s,flush=True)))
