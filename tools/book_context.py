"""Book-scoped story records and palette lookup. No client sessions or API calls."""
import json
import re
from mip.cloth_book import child, ensure
from mip.runtime import fingerprint
import book_pairs as bp
import manga_ai as ai


VERSION = 'reading-outline/1'
AMBIGUOUS_FLUIDS = {'fluid','liquid','moisture','discharge','droplets','drops','wetness','stain',
                    'splash','stream','traces','body fluid','body fluids','unknown fluid','spray'}
NAMED_SUBSTANCES = frozenset({'urine','feces','faeces','excrement','semen','blood',
                              'saliva','tears','sweat','breast milk','vomit'})


def temporary(kind,part):
    return kind=='fluid' or key(part) in {'feces','faeces','stool','excrement','urine','blood','semen'}


def sources(rows):
    return [[r['scan']['position']+1,r['scan']['sha256']] for r in rows]


def policy():
    return fingerprint([ai.GEOMETRY,ai.rules(),ai.TASKS['overview'],ai.SCHEMAS['overview']])


def save(base,rows,selected,sections,provider,*,views=None):
    """Keep enough evidence for another adviser to resume without the original Logs."""
    doc=dict(version=VERSION,book=base.name,policy=policy(),provider=provider,
             sources=sources(rows),selected=[i+1 for i in selected],sections=sections)
    if views:
        doc['restored_views']=views
    validate(doc,base)
    path=child(child(base,'.context'),fingerprint(doc)+'.json')
    bp.exclusive(path,bp.serialize(doc))
    return doc


def validate(doc,base):
    ensure(doc['version']==VERSION and doc['book']==base.name,'Обзор принадлежит другому изданию.')
    ensure([n for n,_ in doc['sources']]==list(range(1,len(doc['sources'])+1)),
           'Нарушена нумерация книги.')
    seen=[]
    for section in doc['sections']:
        ai.validate({k:v for k,v in section.items() if k!='numbers'},ai.SCHEMAS['overview'])
        ensure(section['status']=='ok','Обзор не подтверждён.')
        seen.extend(section['numbers'])
    ensure(seen and seen==doc['selected']==sorted(set(seen)) and 1<=seen[0]<=seen[-1]<=len(doc['sources']),
           'Обзор не покрывает выбранные страницы.')


def best(base,*,rows=None,selected=(),records=(),views=None):
    """Never infer compatibility from title, provider or matching page numbers alone."""
    required=set(i+1 for i in selected)
    expected=sources(rows) if rows is not None else None
    active_policy=policy() if expected is not None else None
    skipped={i+1 for i in bp.attention(base)}
    valid=[]
    for path in child(base,'.context').glob('*.json'):
        if not re.fullmatch('[a-f0-9]{64}',path.stem):
            continue
        doc=json.loads(child(path.parent,path.name).read_bytes())
        ensure(fingerprint(doc)==path.stem,'Контрольная сумма обзора книги не совпала.')
        validate(doc,base)
        if skipped.intersection(doc['selected']):
            continue
        if expected is not None and (expected!=doc['sources'] or doc['policy']!=active_policy):
            continue
        if not required.issubset(doc['selected']):
            continue
        if expected is not None and any(doc.get('restored_views',{}).get(str(i)) !=
                                        (views or {}).get(str(i)) for i in required):
            continue
        by_number=dict(doc['sources'])
        if any(by_number.get(r['number'])!=r['scan'] for r in records):
            continue
        valid.append((len(doc['selected']),path.stat().st_mtime_ns,path.stem,doc))
    return max(valid)[-1] if valid else None


def key(text):
    return ' '.join(text.replace('_',' ').casefold().split())


def substance_key(owner,part,kind,timeline):
    """A colour sample only. Never infer that a previous mark is still visible."""
    who,what,when=key(owner),key(part),key(timeline)
    if (not who or who in {'scene','unknown','uncertain'} or not when
            or when in {'unknown','uncertain'} or what not in NAMED_SUBSTANCES):
        return None
    if kind=='fluid' or (kind=='prop' and what in {'feces','faeces','excrement'}):
        return who,what,kind,when
    return None


def place(frame):
    label=' '.join(frame.get('location','').split())
    basis=' '.join(frame.get('place_evidence','').split())
    if not basis or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 _'-]{1,55}",label):
        return ''
    if key(label) in {'unknown','unsure','unclear','none','interior','exterior','outside','inside',
                       'street','room','house','background','scene','same','n/a','other','location'}:
        return ''
    return label


def palette(records,number):
    """Complete local index. Short model prompts need not carry an entire book."""
    tones,locations,substances={},{},{}
    for row in sorted(records,key=lambda r:(-abs(r['number']-number),-r['number'])):
        for o in row['observations']:
            if temporary(o['kind'],o['part']):
                trace=substance_key(o['owner'],o['part'],o['kind'],o.get('timeline',''))
                if trace and row['number']<number and o.get('state') in ('visible','partial'):
                    # Preserve an evidenced cover reference over later proposals.
                    source=o.get('source','proposed')
                    if substances.get(trace,{}).get('source')!='cover' or source=='cover':
                        substances.pop(trace,None)
                        substances[trace]=dict(owner=o['owner'],part=o['part'],kind=o['kind'],
                            timeline=o['timeline'],tone=o['tone'],source=source,number=row['number'])
                        if o.get('rgb'):
                            substances[trace]['rgb']=o['rgb']
                continue
            identity=(key(o['owner']),key(o['part']),o['kind'])
            tone=dict(owner=o['owner'],part=o['part'],kind=o['kind'],tone=o['tone'],
                      source=o.get('source','proposed'),number=row['number'])
            if o.get('rgb'):
                tone['rgb']=o['rgb']
            if identity[0]=='scene':
                if not (o.get('fixed') and o.get('location') and o['kind']=='prop'):
                    continue
                identity=(key(o['location']),identity[1],identity[2])
                tone.update(location=o['location'],evidence=o.get('place_evidence','')[:140])
                table=locations
            else:
                table=tones
            if table.get(identity,{}).get('source')=='cover' and tone['source']!='cover':
                continue
            table.pop(identity,None)
            table[identity]=tone
    result=dict(base_tones=list(tones.values()),locations=list(locations.values()))
    if substances:
        result['substance_tones']=list(substances.values())
    return result
