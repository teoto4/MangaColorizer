"""Rebuildable local book memory. Receipts and active Fix revisions own the facts."""
import json
import threading
import book_pairs as bp
import book_context as context
from mip.cloth_book import child, ensure
from mip.runtime import digest, fingerprint
import manga_ai as ai

VERSION = 'book-memory/1'
LOCK = threading.RLock()


def _confirmed(base, page, view):
    """Follow only the current branch. A preview or an undone edit is never evidence."""
    name = page['name']
    work = child(child(child(base,'Fixed'),view),name+'.png')
    if not work.is_file():
        return []
    key = digest(work)
    history = child(child(child(base,'.history'),view),name)
    edits, seen = [], set()
    while key != page[view]:
        ensure(len(key)==64 and key not in seen and len(seen)<500,'Повреждена цепочка Fix.')
        seen.add(key)
        info = json.loads(child(history,key+'.json').read_bytes())
        ensure(info['view']==view and info['page']==name and info['after']==key
               and info['base']==page[view] and info['outside']==0
               and info['mask']==digest(child(history,key+'-mask.png'))
               and digest(child(history,key+'.png'))==key,'Не удалось подтвердить историю Fix.')
        meta=info['meta']
        loc=meta.get('location') or {}
        edits.append(dict(view=view,revision=key,owner=meta.get('owner',''),part=loc.get('part',''),
                          color=meta.get('color',''),kind=meta.get('kind','unknown'),strength=meta.get('strength'),
                          provider=meta.get('provider','legacy'),region=info['bbox'],
                          pinned=meta.get('palette_lock') is True))
        key=info['before']
    return edits[::-1]


def snapshot(base, pages=None):
    records=[]
    for page in (bp.catalog(base) if pages is None else pages):
        ctx=page['context']
        edits=[e for view in bp.VIEWS for e in _confirmed(base,page,view)]
        records.append(dict(number=page['scan']['position']+1,name=page['name'],scan=page['scan']['sha256'],
                            provider=ctx.get('provider','archive'),cover=page['cover'],
                            synopsis=ctx.get('synopsis',''),panels=ctx.get('panels',''),
                            names=ctx.get('names',[]),event=ctx.get('event',''),
                            story=ctx.get('story',''),palette=ctx.get('palette',''),
                            observations=ctx.get('observations',[]),uncertain=ctx.get('uncertain',''),
                            wardrobe=ctx.get('wardrobe',[]),overview=ctx.get('overview',''),
                            accepted_fixes=edits))
    outline=context.best(base,records=records)
    # Older books have only the summaries embedded in the individual receipts.
    result=dict(version=VERSION,book=base.name,rule_version=fingerprint(ai.rules()),pages=records)
    if outline:
        result['outline']=outline
    flags=bp.attention(base)
    if flags:
        result['attention']=list(flags.values())
    end=max((p['number'] for p in records),default=0)+1
    result['palette_index']=context.palette(records,end)
    if any(p['names'] for p in records):
        # A local, rebuildable index for the reader. Never feed this completed
        # index to the first reading of a page further back in the story.
        index=narrative(records,end,bounded=False)
        result['name_index']={k:index[k] for k in ('people','name_conflicts')}
    return result


def rebuild(base):
    with LOCK:
        data=snapshot(base)
        path=child(base,'Memory.json')
        if path.exists():
            previous=json.loads(path.read_bytes())
            ensure(previous.get('version')==VERSION and previous.get('book')==base.name,
                   'Memory.json занят пользовательским файлом.')
            if previous==data:
                return data
        bp.atomic(path,bp.serialize(data))
        return data


def remember(base):
    # A committed PNG is still valid when the disposable index cannot be written.
    try:
        rebuild(base)
        return ''
    except (OSError,ValueError,TypeError,KeyError,AttributeError):
        return 'Копия сохранена. Индекс Memory.json не обновился. Проверьте доступ и историю Fix.'


def swatches(data):
    """Only explicit choices on the active branches. A local fix alone is not a book rule."""
    out=[]
    for row in data['pages']:
        for edit in row['accepted_fixes']:
            if edit.get('pinned') and edit.get('strength')==1:
                out.append(dict(number=row['number'],**{k:edit[k] for k in
                                ('owner','part','kind','view','color')}))
    return out


def narrative(rows,number,*,bounded=True):
    """Rebuild from the matched receipts, not from stale indices or this chat."""
    past=sorted((r for r in rows if r['number']<number),key=lambda r:r['number'])
    evidence={}
    last_seen={}
    events=[]
    for row in past:
        n=row['number']
        text=row.get('event') or row.get('synopsis','')
        if text:
            events.append(dict(number=n,event=text[:210]))
        for obs in row.get('observations',[]):
            last_seen[context.key(obs['owner'])]=n
        for mention in row.get('names',[]):
            who=context.key(mention['owner'])
            if not who or who=='scene' or last_seen.get(who)!=n:
                continue
            names=evidence.setdefault(who,{})
            normal=context.key(mention['name']).replace('ё','е')
            names.setdefault(normal,dict(owner=mention['owner'],name=mention['name'],
                number=n,panel=mention['panel'],quote=mention['quote'][:100],
                evidence=mention['evidence'][:120],source='page_reading'))
    people=[]
    conflicts=[]
    by_name={}
    for who,names in evidence.items():
        for normal in names:
            by_name.setdefault(normal,[]).append(who)
    for who,names in sorted(evidence.items(),key=lambda pair:-last_seen[pair[0]]):
        others=sorted({other for n in names for other in by_name[n] if other!=who})
        if len(names)==1 and not others:
            people.append(dict(next(iter(names.values())),last_seen=last_seen[who]))
        else:
            conflicts.append(dict(owner=who,other_owners=others[:4],
                                  readings=[dict(name=v['name'],number=v['number'])
                                            for v in list(names.values())[:4]]))
    if not bounded:
        return dict(events=events,people=people,name_conflicts=conflicts)
    # Keep every short chapter. For longer works sample the arc including
    # the opening, always retaining the last six transitions intact.
    if len(events)>20:
        early=events[:-6]
        events=[early[round(i*(len(early)-1)/13)] for i in range(14)]+events[-6:]
    return dict(events=events,people=people[:20],name_conflicts=conflicts[:8])


def compact(data,number,*,view=None,review=False):
    """Bounded context for all transports, prioritising recent changes and the target."""
    rows=data['pages']
    nearby=sorted(rows,key=lambda r:(abs(r['number']-number),r['number']))[:ai.settings()['recent_pages']+1]
    near=[dict(number=p['number'],synopsis=str(p['synopsis'])[:550],palette=str(p['palette'])[:750],
               panels=str(p['panels'])[:520]) for p in sorted(nearby,key=lambda p:p['number'])]
    palette=context.palette(rows,number)
    edits={}
    outfits={}
    for p in sorted(rows,key=lambda r:-abs(r['number']-number)):
        if p['number']<number and number-p['number']<=4:
            for o in p['observations']:
                if o['kind']!='garment' or o['owner']=='scene':
                    continue
                k=(context.key(o['owner']),context.key(o['part']))
                outfits.pop(k,None)
                if o.get('state') in ('worn','raised','lowered','pulled_aside'):
                    outfits[k]=dict(owner=o['owner'],part=o['part'],tone=o['tone'],state=o['state'],
                                    timeline=o.get('timeline',''),number=p['number'],
                                    evidence=o.get('evidence','')[:130],at=o.get('at','')[:80])
        for e in p['accepted_fixes']:
            if not e['part'] or not e['owner'] or not e['color'] or view and e['view']!=view:
                continue
            key=(e['owner'],e['part'],e['view'])
            edits.pop(key,None)
            edits[key]=dict(number=p['number'],kind=e.get('kind','unknown'),region=e.get('region'),
                            **{k:e[k] for k in ('owner','part','view','color','strength')})
    # Legacy summaries saved in page receipts have no source range. Once a page
    # has been excluded, only an outline checked against that exclusion is safe.
    summaries=[] if data.get('attention') else list(dict.fromkeys(
        str(p['overview'])[:540] for p in nearby if p.get('overview')))
    sections=data.get('outline',{}).get('sections',[])
    if sections:
        ordered=sorted(sections,key=lambda s:min(abs(n-number) for n in s['numbers']))
        summaries=list(dict.fromkeys([s['summary'][:540] for s in ordered[:3]]+summaries))
    result=dict(**narrative(rows,number),nearby=near,story=summaries[:3],base_tones=palette['base_tones'][-36:],
                locations=palette['locations'][-16:],
                outfit_examples=list(outfits.values())[-8:],
                approved_local_changes=list(edits.values())[-16:])
    if view or review:
        # During Fix or a finished-book audit, a later line can resolve an
        # earlier unnamed speaker. Keep the actual time of the reveal explicit.
        owners={context.key(o['owner']) for r in rows if r['number']==number for o in r['observations']}
        index=data.get('name_index',{})
        if index and owners:
            result['people']=[p for p in index['people'] if context.key(p['owner']) in owners][:20]
            result['name_conflicts']=[p for p in index['name_conflicts'] if p['owner'] in owners][:8]
    pins=sorted(swatches(data),key=lambda p:abs(p['number']-number))
    if pins:
        result['book_swatches']=pins[:40]
    return result
