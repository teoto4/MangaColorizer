"""Rebuildable local book memory. Receipts and active Fix revisions own the facts."""
import json
import threading
import book_pairs as bp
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
                            story=ctx.get('story',''),palette=ctx.get('palette',''),
                            observations=ctx.get('observations',[]),uncertain=ctx.get('uncertain',''),
                            wardrobe=ctx.get('wardrobe',[]),overview=ctx.get('overview',''),
                            accepted_fixes=edits))
    return dict(version=VERSION,book=base.name,rule_version=fingerprint(ai.rules()),pages=records)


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


def compact(data,number,*,view=None):
    """Bounded context for all transports, prioritising recent changes and the target."""
    rows=data['pages']
    nearby=sorted(rows,key=lambda r:(abs(r['number']-number),r['number']))[:ai.settings()['recent_pages']+1]
    near=[dict(number=p['number'],synopsis=str(p['synopsis'])[:550],palette=str(p['palette'])[:750],
               panels=str(p['panels'])[:520]) for p in sorted(nearby,key=lambda p:p['number'])]
    tones={}
    edits={}
    for p in sorted(rows,key=lambda r:-abs(r['number']-number)):
        for o in p['observations']:
            if o['owner']!='scene':
                key=(o['owner'],o['part'],o['kind'])
                tones.pop(key,None)
                tones[key]=dict(owner=o['owner'],part=o['part'],kind=o['kind'],tone=o['tone'],
                                source=o.get('source','proposed'),number=p['number'])
        for e in p['accepted_fixes']:
            if not e['part'] or not e['owner'] or not e['color'] or view and e['view']!=view:
                continue
            key=(e['owner'],e['part'],e['view'])
            edits.pop(key,None)
            edits[key]=dict(number=p['number'],kind=e.get('kind','unknown'),region=e.get('region'),
                            **{k:e[k] for k in ('owner','part','view','color','strength')})
    summaries=list(dict.fromkeys(str(p['overview'])[:540] for p in nearby if p.get('overview')))
    result=dict(nearby=near,story=summaries[:3],base_tones=list(tones.values())[-36:],
                approved_local_changes=list(edits.values())[-16:])
    pins=sorted(swatches(data),key=lambda p:abs(p['number']-number))
    if pins:
        result['book_swatches']=pins[:40]
    return result
