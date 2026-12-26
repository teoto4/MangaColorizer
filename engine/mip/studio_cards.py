"""Persistent character cards and their original-image evidence."""
from copy import deepcopy
from pathlib import Path
import re
from uuid import uuid4

from .knowledge import Knowledge
from .runtime import fingerprint, digest


KIND = 'character.roster'
STYLES = ('canonical','confirmed','assumed','alternative','lighting')
FIELDS = ('hair','eyes','skin','clothes','accessories')
VIEWS = ('','front','side','back','angle','detail')
EXPRESSIONS = ('','neutral','smile','concern','angry','surprise')


def new_card(name, person='unknown'):
    return dict(id=uuid4().hex,name=name,person=person,features='',refs={},outfits={},
                palettes={key:{} for key in STYLES},changes=[],views={},main=None,
                approved=False,collection='',guide_clothes='')


def clean(value, size=240):
    if not isinstance(value,str):
        raise ValueError('Ожидается текст.')
    return ' '.join(value.split())[:size]


def checked_palette(values):
    if not isinstance(values,dict) or not set(values)<=set(FIELDS):
        raise ValueError('Неизвестное поле палитры.')
    return {key:clean(text,95) for key,text in values.items() if clean(text,95)}


def effective_palette(card,outfit=None):
    return {**card['palettes']['canonical'],**card['palettes']['confirmed'],
            **(outfit.get('colors',{}) if outfit and outfit.get('approved') else {})}


def work_key(source_root,folder):
    relative=folder.resolve().relative_to(source_root.resolve())
    if len(relative.parts)>1 and re.fullmatch(r'(?:chapter|ch|глава)[ _.-]*\d[\w .-]*',relative.name,re.I):
        relative=relative.parent
    return 'input/'+relative.as_posix().casefold()


def valid_ref(path, source_root, sha):
    path=path.resolve()
    if not path.is_relative_to(source_root.resolve()) or not path.is_file() or digest(path)!=sha:
        raise ValueError('Оригинал отсутствует или изменился.')
    return path


def association(ref, face, page_sha):
    from semantic import area,intersection
    if ref['page_sha']!=page_sha:
        return False
    overlap=intersection(ref['face'],face)
    return overlap/max(1, area(ref['face'])+area(face)-overlap)>=.66


def candidates_for(cards,face,source_hash):
    return [card for card in cards.values()
            if any(association(r,face,source_hash) for r in card['refs'].values())]


class Studio:
    def __init__(self,root,source_root=None):
        self.root=Path(root)
        self.source=(source_root or self.root/'input').resolve()
        self.db=Knowledge(self.root/'Logs'/'platform'/'knowledge.sqlite3')

    def load(self,work,version=None):
        row=self.db.get(work,KIND,'roster',version=version)
        if row:
            return row.number,row.value
        if version is not None:
            raise ValueError('Версия карточек не найдена.')
        return 0,dict(cards={},redirects={},imports=[])

    def put(self,work,state,revision,action,*,confirmed=True):
        return self.db.append(work,KIND,'roster',state,
                              dict(source='user' if confirmed else 'guide-import',action=action),
                              status='confirmed' if confirmed else 'hypothesis',expected=revision)

    def source_file(self,ref):
        return valid_ref(self.source/ref['path'],self.source,ref['page_sha'])

    def image(self,ref,part):
        from PIL import Image
        import paint
        path=self.source_file(ref)
        gray=paint.read(path)
        l,t,r,b=ref[part]
        if not (0<=l<r<=gray.shape[1] and 0<=t<b<=gray.shape[0]):
            raise ValueError('Кроп выходит за исходное изображение.')
        return Image.fromarray(gray).crop((l,t,r,b))

    def import_plan(self,folder,plan,origin,*,chapter=None):
        """Use matches in original coordinates, not positional Guide keys."""
        work=work_key(self.source,folder)
        revision,state=self.load(work)
        cards=state['cards']
        groups={}
        for name,page in plan.items():
            path=(folder/name).resolve()
            valid_ref(path,self.source,page['sha'])
            if path.parent!=folder.resolve():
                raise ValueError('Страница вне выбранной главы.')
            for item in page['cast']:
                groups.setdefault(item['card']['key'],[]).append((path,page,item))
        inserted=0
        conflicts=0
        for key,rows in groups.items():
            first=rows[0][2]['card']
            matches={c['id'] for path,page,item in rows
                     for c in candidates_for(cards,item['face'],page['sha'])}
            if len(matches)>1:
                # An imported group may predate a user split. Preserve that split.
                conflicts+=1
                continue
            if matches:
                card=cards[next(iter(matches))]
            else:
                card=new_card(first['name'] or key,first['person'])
                card['collection']=chapter or folder.name
                card['palettes']['assumed']={f:first[f] for f in ('hair','eyes','skin') if first.get(f)}
                card['palette_origin']='Guide · '+origin
                cards[card['id']]=card
            for path,page,item in rows:
                other=candidates_for(cards,item['face'],page['sha'])
                if any(c['id']!=card['id'] for c in other):
                    conflicts+=1
                    continue
                similar=next((r for r in card['refs'].values()
                              if association(r,item['face'],page['sha'])),None)
                if similar:
                    ref_id=similar['id']
                else:
                    ref_id=fingerprint([page['sha'],item['face']])[:28]
                    card['refs'][ref_id]=dict(id=ref_id,path=path.relative_to(self.source).as_posix(),
                        page=path.name,page_sha=page['sha'],chapter=chapter or folder.name,
                        panel=item['panel'],face=item['face'],portrait=item['view'],body=item['rect'],
                        origin='original',view='',expression='',preferred=[])
                    inserted+=1
                clothes=item['card'].get('clothes','')
                if clothes:
                    if not card['guide_clothes']:card['guide_clothes']=clothes
                    outfit=next((o for o in card['outfits'].values() if o['description']==clothes),None)
                    if outfit is None:
                        oid=uuid4().hex
                        outfit=dict(id=oid,name=clothes,description=clothes,colors={},
                                    refs=[],chapters=[],approved=False)
                        card['outfits'][oid]=outfit
                    if ref_id not in outfit['refs']:outfit['refs'].append(ref_id)
                    section=chapter or folder.name
                    if section not in outfit['chapters']:outfit['chapters'].append(section)
        if origin not in state['imports']:
            state['imports'].append(origin)
        if not revision or state!=self.load(work)[1]:
            revision=self.put(work,state,revision,'import Guide observations',confirmed=False)
        return work,revision,inserted,conflicts

    def generation_rows(self,work,card):
        ids={card['id'],*card.get('aliases',[])}
        rows=[r.value for r in self.db.latest(work,'character.candidate')
              if r.value['character'] in ids]
        # A split can invalidate a learned identity even if the portrait stayed.
        anchors={r.value['id']:r.value['anchors'] for r in self.db.latest(work,'studio.adapter')
                 if r.value['kind']=='character'}
        for row in rows:
            row['training_inputs']=sorted({ref for a in row.get('recipe',{}).get('profiles',[])
                                            for ref in anchors.get(a['id'],())})
        return rows

    @staticmethod
    def invalidate(card, rows, affected):
        """A missing source or revoked base cancels all dependent approvals."""
        affected=set(affected)
        while True:
            children={v['id'] for v in rows if any(v.get(k) in affected
                      for k in ('basis','parent','approved_reference'))}
            if children<=affected:
                break
            affected.update(children)
        for key in affected:
            card.setdefault('variant_decisions',{}).pop(key,None)
        card['views']={slot:key for slot,key in card['views'].items() if key not in affected}
        if card['main'] in affected:
            card['main']=None

    def mutate(self,work,revision,request):
        current,state=self.load(work)
        if type(revision) is not int or current!=revision:
            raise ValueError('Карточки изменились. Обновите страницу.')
        cards=state['cards']
        action=request['action']
        if action=='restore':
            _,state=self.load(work,int(request['version']))
            self.put(work,state,revision,action)
            return
        card=cards[request['id']]
        if action=='edit':
            card['name']=clean(request['name'],100) or card['name']
            card['features']=clean(request.get('features',''),280)
            person=request.get('person',card['person'])
            if person not in ('woman','man','unknown'):
                raise ValueError('Неизвестный тип персонажа.')
            card['person']=person
            values=request['palettes']
            card['palettes']={kind:checked_palette(values.get(kind,{})) for kind in STYLES}
            card['approved']=bool(request.get('approve'))
        elif action=='palette-alternative':
            name=clean(request['name'],90)
            if not name:raise ValueError('Укажите название палитры.')
            card.setdefault('alternative_profiles',{})[name]=checked_palette(request.get('colors',{}))
        elif action=='reference':
            ref=card['refs'][request['ref']]
            if request['view'] not in VIEWS or request['expression'] not in EXPRESSIONS:
                raise ValueError('Неизвестный ракурс или выражение.')
            preferred=request.get('preferred',[])
            if not isinstance(preferred,list) or not set(preferred)<= {'portrait','body'}:
                raise ValueError('Неизвестный тип референса.')
            ref.update(view=request['view'],expression=request['expression'],preferred=preferred)
        elif action=='outfit':
            oid=request.get('outfit') or uuid4().hex
            if request.get('outfit') and oid not in card['outfits']:
                raise ValueError('Костюм не найден.')
            refs=list(dict.fromkeys(request.get('refs',[])))
            if not set(refs)<=card['refs'].keys():
                raise ValueError('Референс принадлежит другому персонажу.')
            chapters=list(dict.fromkeys(clean(x,96) for x in request.get('chapters',[]) if clean(x,96)))
            card['outfits'][oid]=dict(id=oid,name=clean(request['name'],96) or 'Костюм',
                description=clean(request['description'],160),colors=checked_palette(request.get('colors',{})),
                refs=refs,chapters=chapters,approved=bool(request.get('approve')))
        elif action=='change':
            text=clean(request['note'])
            if not text:
                raise ValueError('Опишите изменение внешности.')
            card['changes'].append(dict(chapter=clean(request.get('chapter',''),96),note=text))
        elif action=='merge':
            source=cards[request['source']]
            if source is card:raise ValueError('Выберите другую карточку.')
            for ref in source['refs'].values():card['refs'].setdefault(ref['id'],ref)
            card['outfits'].update(source['outfits'])
            card['changes']+=source['changes']
            if effective_palette(source):
                card.setdefault('alternative_profiles',{})[source['name']+' · объединение']=effective_palette(source)
            card['aliases']=list(dict.fromkeys([*card.get('aliases',[]),source['id'],*source.get('aliases',[])]))
            for k,v in source['views'].items():card['views'].setdefault(k,v)
            card.setdefault('variant_decisions',{}).update(source.get('variant_decisions',{}))
            if not card['main'] and source['main'] and source.get('variant_decisions',{}).get(source['main'])=='confirmed':
                card['main']=source['main']
            state['redirects'].update({x:card['id'] for x in card['aliases']})
            del cards[source['id']]
        elif action=='split':
            keys=set(request.get('refs',[]))
            if not keys or not keys<card['refs'].keys():
                raise ValueError('Выберите часть референсов исходной карточки.')
            source=new_card(clean(request.get('name',''),100) or 'Новый персонаж',card['person'])
            source['collection']=card['collection']
            for key in card['refs'].keys() & keys:source['refs'][key]=card['refs'][key]
            for key in keys:del card['refs'][key]
            rows=self.generation_rows(work,card)
            self.invalidate(card,rows,{v['id'] for v in rows
                                       if keys.intersection(v['inputs']+v['training_inputs'])})
            for old in card['outfits'].values():
                subset=[ref for ref in old['refs'] if ref in keys]
                if subset:
                    oid=uuid4().hex
                    source['outfits'][oid]=dict(deepcopy(old),id=oid,refs=subset,approved=False)
                    old['refs']=[ref for ref in old['refs'] if ref not in keys]
            cards[source['id']]=source
        elif action in ('approve','reject','primary'):
            candidates={c['id']:c for c in self.generation_rows(work,card)}
            candidate=candidates[request['candidate']]
            decision=card.setdefault('variant_decisions',{})
            if action=='reject':
                self.invalidate(card,candidates.values(),{candidate['id']})
                decision[candidate['id']]='rejected'
            elif action=='approve':
                required=set(candidate['inputs']+candidate['training_inputs'])
                if candidate.get('recipe',{}).get('acting'):
                    from . import studio_acting
                    studio_acting.confirmed(self,card,candidates.values(),candidate['approved_reference'])
                if not required<=card['refs'].keys():
                    raise ValueError('Оригиналы этого варианта перенесены в другую карточку.')
                for ref_id in required:
                    self.source_file(card['refs'][ref_id])
                if candidate.get('basis'):
                    base=candidates.get(candidate['basis'])
                    if not base or base.get('layer')!='base' or decision.get(base['id'])!='confirmed':
                        raise ValueError('Сначала подтвердите связанную базовую фигуру.')
                    self.candidate_file(base)
                self.candidate_file(candidate)
                decision[candidate['id']]='confirmed'
                card['views'][candidate['slot']]=candidate['id']
            else:
                if candidate.get('layer')=='base':
                    raise ValueError('Для основного образа используйте портрет или вариант в одежде.')
                if decision.get(candidate['id'])!='confirmed':
                    raise ValueError('Сначала подтвердите вариант.')
                self.candidate_file(candidate)
                card['main']=candidate['id']
                card['approved']=True
        else:
            raise ValueError('Неизвестная операция.')
        self.put(work,state,revision,action)

    def candidate_file(self,candidate):
        key=candidate['id']
        if not re.fullmatch('[a-f0-9]{32}',key):raise ValueError('Вариант не найден.')
        path=self.root/'Logs'/'character-studio'/key/'candidate.png'
        if not path.is_file() or digest(path)!=candidate['recipe']['image_sha256']:
            raise ValueError('Изображение варианта отсутствует или изменилось.')
        return path

    def enrich(self,folder,pages,plan):
        """Expose approved card and outfit versions to automatic Start."""
        work=work_key(self.source,folder)
        rev,state=self.load(work)
        cards={c['id']:c for c in state['cards'].values() if c['approved']}
        if not cards:
            return plan
        updated=deepcopy(plan or {})
        for file in pages:
            page=updated.get(file.name)
            sha=page['sha'] if page else digest(file)
            linked=[(c,r) for c in cards.values() for r in c['refs'].values() if r['page_sha']==sha]
            if not linked:
                continue
            if page is None:
                page=dict(sha=sha,scene=dict(place='',light='',note='',crowd=False,cut=False,warm=False),
                          cast=[],frames={},areas=[],single=False)
                updated[file.name]=page
            for card,ref in linked:
                matches=[item for item in page['cast'] if association(ref,item['face'],sha)]
                if len(matches)>1 or len(candidates_for(cards,ref['face'],sha))!=1:
                    continue
                outfits=[o for o in card['outfits'].values() if o['approved'] and ref['id'] in o['refs']]
                outfit=outfits[0] if len(outfits)==1 else None
                palette=effective_palette(card,outfit)
                if matches:
                    item=matches[0]
                else:
                    item=dict(face=ref['face'],view=ref['portrait'],rect=ref['body'],panel=ref['panel'],
                              card=dict(key=card['id'],name=card['name'],person=card['person']))
                    page['cast'].append(item)
                item['card'].update({f:palette[f] for f in ('hair','eyes','skin') if f in palette})
                if outfit:
                    item['card']['clothes']=outfit['description']
                    if outfit['colors'].get('clothes'):
                        item['card']['clothes']+='; garment color '+outfit['colors']['clothes']
                item['studio']=dict(work=work,character=card['id'],revision=rev,asset=card['main'],
                                    outfit=outfit['id'] if outfit else None,palette=palette,
                                    lighting=card['palettes']['lighting'])
        return updated
