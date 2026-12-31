"""Fit complete colour assignments into one MOSS request, after resolving the book palette."""
from collections import Counter, defaultdict
import re

import book_context as context
import moss_story_direction as direction
from mip.cloth_book import ensure
from mip.runtime import fingerprint


VERSION = 'moss-priority/1'
IDENTITY = {'skin','hair','eyes','iris','irises'}
ANATOMY = frozenset('breast breasts nipple nipples areola areolas areolae vulva vulvae '
                     'labia clitoris vagina anus penis shaft glans scrotum testicle testicles '
                     'genital genitals genitalia perineum foreskin'.split())
ATTACHMENTS = frozenset('ring rings piercing piercings stud chain charm clamp bell pendant '
                         'ornament clasp chainlet'.split())
SUBSTANCES = frozenset('urine feces faeces excrement semen blood vomit'.split())
MOVED = {'raised','lowered','pulled_aside','detached'}
ORDINARY_FLUIDS = {'water','tears','sweat','saliva'} | context.AMBIGUOUS_FLUIDS
# Check only explicit material nouns in the visual sentence, never dialogue,
# guesses or verbs. A verb alone does not establish visibility.
CHECK_NOUNS = (
    {'urine'}, {'feces','faeces','excrement'}, {'semen'}, {'vomit'},
    {'vulva','vulvae','labia'}, {'clitoris'}, {'vagina'}, {'penis','glans','shaft','foreskin'},
    {'scrotum','testicle','testicles'},
    {'anus'}, {'nipple','nipples'}, {'areola','areolas','areolae'},
)


def terms(text):
    return set(re.findall('[a-z]+',text.casefold()))


def check_scene(scene,rows):
    mentioned=terms(scene)
    visible=set()
    for row in rows:
        visible.update(terms(row['part']))
    missing=[]
    for group in CHECK_NOUNS:
        # "shaft" on its own can also be a mechanical part.
        named=(group & mentioned)-{'shaft'}
        if named and not group.intersection(visible):
            missing.append(sorted(named)[0])
    if missing:
        raise ValueError('В scene без видимой цветовой записи: '+', '.join(missing)+
                         '. Сверь со сканом. Для видимого дай part, tone и at. '
                         'Скрытое и упомянутое только в речи исключи из scene.')


def key_action(o,scene):
    # These are floors for observations actually present on the scan. Never
    # insert an object, infer its visibility, or choose its colour from words.
    words=terms(o['part'])
    # A fitting can be carried by a different owner. Keep its own colour
    # and attachment point even when the reader labelled it as decoration.
    attached=(o['kind'] in {'prop','garment'} and bool(words & ATTACHMENTS)
              and bool((words | terms(o['at'])) & (ANATOMY-{'shaft'})))
    return (o.get('focus')=='action' or o['kind']=='intimate'
            or attached
            or o['kind']=='body' and bool(words & ANATOMY)
            or bool(words & SUBSTANCES)
            or o['kind']=='fluid' and context.key(o['part']) not in ORDINARY_FLUIDS
            or o['kind'] in {'prop','fluid'} and len(context.key(o['part']))>2
            and ' '+context.key(o['part'])+' ' in scene)


def classify(rows,scene):
    """Reserve actions and wardrobe states separately from optional longer addresses."""
    check_scene(scene,rows)
    sentence=' '+' '.join(re.findall('[a-z0-9]+',scene.casefold()))+' '
    primary={o['owner'] for o in rows if o.get('focus')=='lead' or key_action(o,sentence)}
    actors=Counter(o['owner'] for o in rows if o['owner']!='scene' and o['state']!='detached')
    primary.discard('scene')
    if not primary:
        primary.update(owner for owner,_ in actors.most_common(2))
    anatomy={(o['panel'],o['owner']) for o in rows if o['kind']=='intimate' or
             o['kind']=='body' and terms(o['part']) & ANATOMY}
    for o in rows:
        role=o.get('focus','')
        main=o['owner'] in primary
        # A panel can contain many unrelated contacts. Require an actual
        # attachment or a named boundary, not just another part of this body.
        edge=role=='contact' and (bool(terms(o['at']) & (ANATOMY-{'shaft'}))
                                  or (o['panel'],o['owner']) in anatomy and bool(terms(o['part']) & ATTACHMENTS))
        prior=bool(o.get('prior_number')) or o['source']=='cover'
        feature=o['kind']=='body' and bool(terms(o['part']) & IDENTITY)
        costume=o['kind']=='garment' and o.get('zone')!='accessory'
        if key_action(o,sentence) or edge:
            rank,required=1,'address'
        elif o['state'] in MOVED or o.get('return_basis'):
            rank,required=2,'address'
        elif o.get('bare') or role=='lead' or main and (feature or costume):
            rank,required=2,'tone'
        elif prior and o['owner']!='scene':
            rank,required=2,''
        elif role=='contact' or o['kind'] in {'body','fluid','garment'} or main:
            rank,required=3,''
        else:
            rank,required=(5 if role=='detail' else 4),''
        o.update(priority=rank,required=required)
    # A cropped lead might have just a hand or a recognisable possession.
    for owner in primary:
        visible=[o for o in rows if o['owner']==owner and o['state']!='detached']
        if visible and not any(o['required'] for o in visible):
            anchor=min(visible,key=lambda o:(o['priority'],not o['prior_number']))
            anchor.update(priority=2,required='tone')
    if not any(o['required'] for o in rows):
        # A landscape or a single object still needs at least one colour.
        min(rows,key=lambda o:(o['priority'],not o['prior_number']))['required']='tone'


def terms_for(o):
    owner='' if o['owner']=='scene' or o['state']=='detached' else o['owner']
    state='bare' if o.get('bare') else direction.LABELS.get(o['state'],'')
    core=' '.join(s for s in (o['tone'],o['part'],state) if s)
    return owner,core,o.get('moss_at',o['at']).strip().rstrip('.')


def units(rows,share):
    # The only movable palette entries are stable, identical features of
    # one person. Never globalise a contact, pose, outfit, trace or location.
    repeats=defaultdict(list)
    if share:
        for i,o in enumerate(rows):
            if (o['kind']=='body' and o['owner']!='scene' and not o.get('bare') and o['focus']!='contact'
                    and o['required']!='address' and o['priority']==2
                    and terms(o['part']) & IDENTITY):
                repeats[o['owner'],o['part'],o['tone']].append(i)
    groups={i:ids for ids in repeats.values() if len(ids)>1 for i in ids}
    for i,o in enumerate(rows):
        ids=groups.get(i,[i])
        if i!=ids[0]:
            continue
        owner,core,at=terms_for(o)
        shared=len(ids)>1
        yield dict(ids=ids,panel=0 if shared else o['panel'],owner=owner,core=core,
                   address='' if shared else at,priority=o['priority'],
                   minimum=max({'':0,'tone':1,'address':2}[rows[j]['required']] for j in ids),
                   known=any(rows[j]['prior_number'] or rows[j]['source']=='cover' for j in ids))


def pack(page,rows,budget,share):
    """Spend on whole clauses. First reserve ALL mandatory entries, including late inserts."""
    prefix='comic. Preserve ink and text. '+page['scene']
    if prefix[-1] not in '.!?':
        prefix+='.'
    labels=['']+[f['where'] for f in page['frames']]
    parts=list(units(rows,share))
    levels=[0]*len(parts)
    panels=set()
    owners=set()
    remaining=budget-len(prefix)

    def place(i,level):
        nonlocal remaining
        unit=parts[i]
        panel,owner=unit['panel'],unit['owner']
        cost=0
        if not levels[i]:
            # Every new term accounts for its separator, including the
            # initial space and final period of a new panel.
            cost=len(unit['core'])+2
            if panel and panel not in panels:
                cost+=len(labels[panel])+2
            if owner and (panel,owner) not in owners:
                cost+=len(owner)+1
        if level==2:
            cost+=len(unit['address'])+1
        if cost>remaining:
            return False
        remaining-=cost
        levels[i]=level
        panels.add(panel)
        owners.add((panel,owner))
        return True

    extras=[]
    for i,unit in enumerate(parts):
        level=unit['minimum']
        if level and not place(i,level):
            return None
        if not level:
            extras.append((unit['priority'],1,not unit['known'],i))
        if level<2 and unit['address']:
            extras.append((unit['priority'],2,not unit['known'],i))
    for _,level,_,i in sorted(extras):
        if level==1 or levels[i]:
            place(i,level)

    blocks={}
    status=['memory_only']*len(rows)
    for unit,level in zip(parts,levels):
        if not level:
            continue
        panel=unit['panel']
        phrase=unit['core']+(' '+unit['address'] if level==2 else '')
        blocks.setdefault(panel,{}).setdefault(unit['owner'],[]).append(phrase)
        for j in unit['ids']:
            status[j]='present' if level==2 else 'short_address' if panel else 'shared_tone'
    lines=[prefix]
    for panel in sorted(blocks):
        groups=[' '.join(filter(None,(who,', '.join(items)))) for who,items in blocks[panel].items()]
        lines.append((labels[panel]+', ' if panel else '')+'. '.join(groups)+'.')
    text=' '.join(lines)
    ensure(len(text)==budget-remaining,'Ошибка подсчёта длины команды MOSS.')
    return text,status,'shared' if share else 'panels'


class AddressOverflow(ValueError):
    """Only address wording can be shortened on the single review turn."""
    def __init__(self,page,rows,budget):
        super().__init__('Не поместились действие и обязательные цвета. Сократи адреса, '
                         'сохрани объекты, границы контакта и состояния одежды.')
        targets=[dict(panel=o['panel'],where=page['frames'][o['panel']-1]['where'],
                      owner=o['owner'],part=o['part'],kind=o['kind'],at=o['at'])
                 for o in rows if o['required']=='address']
        self.request=dict(scene=page['scene'],budget=budget,addresses=targets)


def shorten(rows,addresses):
    # One unique subject per panel, verified by direction.render. Keep the
    # original at, narrative, evidence and swatches in the local record.
    def key(o):
        return o['panel'],o['owner'],o['kind'],o['part']
    targets={key(o):o for o in rows if o['required']=='address'}
    anchors={'left','right','above','below','under','over','inside','outside',
             'behind','front','between','upper','lower','top','bottom','bare',
             'beside','beneath','against','near','edge','rim','border','tip',
             'round','oval','curved','tapered','long','short','narrow','wide','not'}
    for item in addresses:
        original=targets.pop(key(item),None)
        ensure(original is not None,'Сокращение изменило кадр, владельца или материал.')
        brief=direction.wording(item['at']).rstrip('.')
        before=original['at'].strip().rstrip('.')
        # Allow removing redundant words, never inserting a new colour or
        # reversing an edge. A rejected change leaves the long address intact.
        words=re.findall('[a-z0-9]+',brief.casefold())
        original_words=iter(re.findall('[a-z0-9]+',before.casefold()))
        if (len(brief)<len(before) and terms(brief) and all(word in original_words for word in words)
                and (terms(before) & anchors)<=terms(brief)):
            original['moss_at']=brief


def reduce_prompt(page,rows,budget,addresses=None):
    if addresses is not None:
        shorten(rows,addresses)
    candidates=[c for share in (False,True) if (c:=pack(page,rows,budget,share))]
    if not candidates:
        raise AddressOverflow(page,rows,budget)
    def score(candidate):
        # Compare by priority before counting any optional background details.
        covered=Counter((o['priority'],s) for o,s in zip(rows,candidate[1]))
        return tuple(v for k in range(1,6) for v in
                     (-covered[k,'memory_only'],covered[k,'present'])) + (-candidate[1].count('shared_tone'),)
    return max(candidates,key=score)


def receipt(scene,rows,budget,text,status,mode):
    ensure(len(rows)==len(status),'Нет сведений о передаче части материалов.')
    for o,s in zip(rows,status):
        o['delivery']=s
    return dict(version=VERSION,mode=mode,scene=scene,budget=budget,used=len(text),
                digest=fingerprint([scene,rows,text]))


def verify(ctx):
    """Check the final command and its indexed bindings, even on cached plans."""
    log=ctx['prompt_plan']
    text=ctx['prompt']
    rows=ctx['observations']
    rgb=log.get('variant')=='B'
    if rgb:
        import moss_hex
        ensure(log['budget']==moss_hex.MAX_CHARS and log['token_limit']==moss_hex.MAX_TOKENS
               and log['tokens']==moss_hex.check(text),'Изменился размер запроса B.')
    modes={'hex','hex-group','hex-panels','hex-shared'} if rgb else {'original','compact','panels','shared'}
    ensure(log['version']==VERSION and log['used']==len(text)<=log['budget']
           and (rgb or log['budget']<=1780) and log['mode'] in modes
           and log['scene'] and log['scene'] in text
           and log['digest']==fingerprint([log['scene'],rows,text]),
           'Команда MOSS не соответствует плану приоритетов.')
    if 'analysis' in ctx:
        ensure(direction.wording(ctx['analysis']['scene'])==log['scene'],
               'Событие в MOSS расходится с разбором.')
    for o in rows:
        sent=o['delivery']
        if rgb:
            ensure(moss_hex.valid(o.get('rgb')),'Нет HEX в плане MOSS.')
        entry=dict(o,tone=o['rgb']) if rgb else o
        owner,core,address=terms_for(entry)
        if o['required']=='address':
            ensure(sent=='present' and address and address in text,'Пропущен обязательный адрес в MOSS.')
        if o['required']:
            ensure(sent!='memory_only' and owner in text and o['part'] in text and entry['tone'] in text,
                   'Пропущена обязательная цветовая привязка в MOSS.')
            if log['mode'] in {'panels','shared','hex-panels','hex-shared','hex'}:
                phrase=core+(' '+address if o['required']=='address' else '')
                ensure(phrase in text,'При сокращении потерялась привязка материала в MOSS.')
