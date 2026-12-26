"""Character Studio operations shared by the local UI and tests."""
import json
import time
from uuid import uuid4

import direction
import guide_selection

from .studio_cards import KIND, Studio, clean, work_key
from .runtime import digest
from . import studio_library as library


class Controller:
    def __init__(self,root,session):
        self.repo=Studio(root,session.src)
        self.session=session
        self.status={'phase':'idle'}

    def work(self,group):
        if group not in self.session.groups:
            raise ValueError('Выберите папку с оригиналами.')
        folder=(self.repo.source/group).resolve()
        return folder,work_key(self.repo.source,folder)

    def collection(self,group):
        _,work=self.work(group)
        revision,state=self.repo.load(work)
        cards=[]
        for card in state['cards'].values():
            rows=self.repo.generation_rows(work,card)
            candidates=[r for r in rows if r.get('label') not in ('text','refs')
                        or r['id'] in card.get('variant_decisions',{})]
            # A distance is not an identity verdict. Keep v1 for comparison, never recommend it.
            adapters = [{k: entry[k] for k in ('id','name','kind','strength','source')}
                        for entry in library.catalog(self.repo,work,card).values()]
            cards.append(dict(card,adapters=adapters,candidates=[dict(v,recommended=False) for v in candidates]))
        cards.sort(key=lambda card:(not card['approved'],-len(card['refs']),card['name'].casefold()))
        return dict(studio_version=4,revision=revision,cards=cards,history=self.repo.db.history(work,KIND,'roster'),status=self.status)

    def import_saved(self,group,active=False):
        folder,_=self.work(group)
        if active:
            session=self.session.active()
            if not hasattr(session,'data') or folder!=session.folder:
                raise ValueError('Сначала откройте анкету выбранной папки.')
            data,form=session.data,session.answers
            source='guide:'+session.store.name
        else:
            exact={name:digest(folder/name) for name in self.session.groups[group]}
            best=None
            for entry in self.session.cache.glob('*'):
                if not entry.is_dir():
                    continue
                try:
                    found=guide_selection.load(entry)
                except (KeyError,ValueError,OSError):
                    continue
                if not found:
                    continue
                scan,answers=found
                if not any(answers['links']) and not answers.get('extra'):
                    continue
                if not all(exact.get(p['name'])==p['sha'] for p in scan['pages']):
                    continue
                rank=(len(scan['pages']),entry.stat().st_mtime_ns)
                if best is None or rank>best[0]:
                    best=rank,entry,scan,answers
            if not best:
                raise ValueError('Нет подходящей анкеты. Сначала найдите героев в Guide и сохраните её.')
            _,entry,data,form=best
            source='guide:'+entry.name
        _,_,inserted,conflicts=self.repo.import_plan(folder,direction.compile_plan(data,form),source)
        return dict(imported=inserted,conflicts=conflicts,pages=len(data['pages']))

    def inspect_ref(self,group,card_id,ref_id,part):
        from io import BytesIO
        if part not in ('portrait','body'):
            raise ValueError('Неизвестный тип кропа.')
        _,work=self.work(group)
        _,state=self.repo.load(work)
        ref=state['cards'][card_id]['refs'][ref_id]
        crop=self.repo.image(ref,part)
        crop.thumbnail((850,1000))
        mem=BytesIO()
        crop.save(mem,format='JPEG',quality=92)
        return mem.getvalue()

    def generate(self,group,request):
        from . import studio_render as render
        from .runtime import local_gpu_job
        _,work=self.work(group)
        revision,state=self.repo.load(work)
        if request['revision']!=revision:
            raise ValueError('Карточки изменились. Обновите страницу.')
        card=state['cards'][request['id']]
        view,stance,expression=(request.get(k) for k in ('view','pose','expression'))
        if view not in render.VIEWS or stance not in render.POSES or expression not in render.EXPRESSIONS:
            raise ValueError('Укажите ракурс, позу и выражение.')
        if expression in ('tears','ahegao') and request.get('layer')!='expression':
            raise ValueError('Создайте выражение во вкладке «Мимика».')
        count=request.get('count',2)
        seed=request.get('seed',42)
        if type(count) is not int or count not in (1,2,3) or type(seed) is not int or not 0<=seed<=2**31-4:
            raise ValueError('Укажите от одного до трёх вариантов и допустимый seed.')
        if request.get('layer'):
            try:
                return self.layered(group,request,work,revision,state,card,view,stance,expression,seed,count)
            except Exception:
                self.status=dict(phase='error',message='Вариант не создан. Предыдущие результаты сохранены.')
                raise
        outfit=card['outfits'][request['outfit']] if request.get('outfit') else None
        if outfit is None and len(card['outfits'])==1:
            outfit=next(iter(card['outfits'].values()))
        refs=card['refs']
        if not refs:
            raise ValueError('Нужны оригинальные референсы.')
        def rank(ref,part):
            l,t,r,b=ref[part]
            return (part in ref['preferred'], bool(outfit and ref['id'] in outfit['refs']),
                    ref['view']==view, (r-l)*(b-t))
        face=(refs[request['face']] if request.get('face')
              else max(refs.values(),key=lambda r:rank(r,'portrait')))
        body=(refs[request['body']] if request.get('body')
              else max(refs.values(),key=lambda r:rank(r,'body')))
        other=[r for r in refs.values() if r['page_sha'] not in {face['page_sha'],body['page_sha']}]
        holdout=max(other,key=lambda r:rank(r,'portrait'),default=None)
        face_image=self.repo.image(face,'portrait')
        inputs=[face_image,self.repo.image(body,'body')]
        matching=self.repo.image(holdout,'portrait') if holdout else face_image
        negative=[]
        for other_card in state['cards'].values():
            if other_card['id']==card['id'] or not other_card['refs']:continue
            ref=max(other_card['refs'].values(),key=lambda r:rank(r,'portrait'))
            negative.append(self.repo.image(ref,'portrait'))
            if len(negative)>=3:break
        visual=None
        edited=request.get('parent')
        correction=clean(request.get('correction',''),280)
        if edited:
            candidate=next((v for v in self.repo.generation_rows(work,card) if v['id']==edited),None)
            if not candidate or not correction:
                raise ValueError('Выберите вариант этой карточки и опишите правку.')
            from PIL import Image
            with Image.open(self.repo.candidate_file(candidate)) as image:inputs.append(image.copy())
        elif card['main'] and request.get('use_main',True):
            anchor=next((v for v in self.repo.generation_rows(work,card) if v['id']==card['main']),None)
            if anchor and card.get('variant_decisions',{}).get(anchor['id'])=='confirmed' and (
                    not outfit or anchor.get('outfit')==outfit['id']):
                from PIL import Image
                with Image.open(self.repo.candidate_file(anchor)) as image:inputs.append(image.copy())
                visual=anchor['id']
        begin=time.perf_counter()
        jobs=([(angle,'stand','neutral') for angle in ('front','side','back','angle')]
              if request.get('series') else [(view,stance,expression)]*count)
        with local_gpu_job(self.repo.root):
            try:
                for n,(view,stance,expression) in enumerate(jobs):
                    self.status=dict(phase='generating',message=f'Вариант {n+1} из {len(jobs)}',group=group)
                    key=uuid4().hex
                    folder=self.repo.root/'Logs'/'character-studio'/key
                    guide_image=(view!='front' or stance!='stand')
                    prompt=render.prompt(card,outfit,view,stance,expression,guide_image)
                    if visual:
                        prompt+=' The additional approved color image shows the costume and proportions. Preserve the face from the original manga references.'
                    if edited:
                        prompt+=' The last colored reference is a draft to revise. Use the original manga references for identity and preserve unchanged details. Revision: '+correction
                    recipe=render.render(self.repo.root,folder,inputs,prompt,view,stance,seed+n,guide_image=guide_image)
                    try:
                        metrics=render.evaluate(folder/'candidate.png',matching,view,negative)
                    except (OSError,ValueError,RuntimeError) as exc:
                        metrics=dict(observations=['Кандидат сохранён. Автоматическая оценка пропущена.'],
                                     error=type(exc).__name__)
                    row=dict(id=key,character=card['id'],view=view,pose=stance,expression=expression,
                             outfit=outfit['id'] if outfit else None,
                             slot='/'.join([view,stance,expression,outfit['id'] if outfit else 'default']),
                             recipe=recipe,prompt=prompt,metrics=metrics,revision=revision,
                             inputs=[face['id'],body['id']],approved_reference=visual,parent=edited,
                             holdout=holdout['id'] if holdout else None,
                             generated_parts='Невидимые части тела, одежда и ракурсы предположительны.',
                             seconds=round(time.perf_counter()-begin,1))
                    (folder/'candidate.json').write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf8')
                    self.repo.db.append(work,'character.candidate',key,row,
                                        dict(source='character-studio',implementation='flux-multiref-v1'))
                self.status=dict(phase='done',message=f'Сохранено вариантов: {len(jobs)}.')
            except Exception:
                self.status=dict(phase='error',message='Генерация остановилась. Уже готовые варианты сохранены.')
                raise

    def layered(self,group,request,work,revision,state,card,view,stance,expression,seed,count):
        from PIL import Image
        from . import studio_layers as layers, studio_render as render
        from .runtime import local_gpu_job
        layer=request['layer']
        if layer=='expression':
            from . import studio_acting
            return studio_acting.create(self,group,request,work,revision,card,expression,seed,count)
        engine=request.get('engine','ink')
        refs=card['refs']
        if not refs or layer not in layers.LAYERS or engine not in layers.ENGINES:
            raise ValueError('Проверьте режим и оригиналы.')
        outfit=card['outfits'][request['outfit']] if request.get('outfit') else None
        camera = request.get('camera','level')
        adapters = library.resolve(self.repo,work,card,request)
        if camera not in layers.CAMERAS or (camera!='level' and layer!='base'):
            raise ValueError('Этот режим камеры доступен для анатомической основы.')
        if (adapters or camera!='level') and (engine=='ink' or layer=='portrait'):
            raise ValueError('Для адаптеров и камеры выберите Anima.')
        if camera in layers.DETAILS or camera=='pose':
            view='back' if camera=='rear' else 'front'
            stance='seat' if camera=='pose' else 'stand'
        if camera!='level' and (request.get('series') or request.get('pin')):
            raise ValueError('Для новой камеры выберите одиночный ракурс без фиксации головы.')
        crops = []
        if layer=='base' and engine in ('snap2','snap3') and not request.get('body'):
            crops = library.original_crops(self.repo,adapters)
        if layer=='portrait':
            view,stance,expression,count,engine='face','stand','neutral',1,'ink'
        elif view=='face':
            raise ValueError('Выберите ракурс в полный рост.')
        if layer in ('base','portrait'):
            outfit=None
        if layer=='wardrobe' and not outfit:
            raise ValueError('Выберите костюм для примерки.')
        series=bool(request.get('series')) and layer in ('base','drawing')
        pin=request.get('pin') is True
        if pin and (series or layer not in ('base','drawing') or view!='front' or stance!='stand'
                    or engine not in ('snap2','snap3')):
            raise ValueError('Для фиксации головы выберите SnapRef, одиночный вид спереди и позу стоя.')
        rows=self.repo.generation_rows(work,card)
        acting=None
        if request.get('acting'):
            if layer not in ('base','drawing') or engine not in ('snap2','snap3') or camera!='level':
                raise ValueError('Для мимики нужен SnapRef с обычной камерой.')
            from . import studio_acting
            acting,acted_face=studio_acting.confirmed(self.repo,card,rows,request['acting'])
            expression=acting['expression']
        basis=None
        base_id=request.get('basis') if layer in ('base','wardrobe') else None
        if base_id or layer=='wardrobe':
            basis=next((v for v in rows if v['id']==base_id and v.get('layer')=='base'),None)
            if not basis or card.get('variant_decisions',{}).get(base_id)!='confirmed':
                raise ValueError('Сначала подтвердите базу этого персонажа.')
            if basis.get('camera','level')!='level':
                raise ValueError('Для примерки и поворота нужна основа с обычной камерой.')
            for ref_id in basis['inputs']:
                self.repo.source_file(refs[ref_id])
            if layer=='wardrobe':
                view,stance,expression=(basis[k] for k in ('view','pose','expression'))
            elif engine not in ('snap2','snap3'):
                raise ValueError('Для связанного ракурса нужен SnapRef.')
        correction=clean(request.get('correction',''),280)
        crowd=[r for c in state['cards'].values() for r in c['refs'].values()]
        scores={}
        def rank(r,part):
            l,t,u,b=r['body']
            x,y,a,c=r['face']
            # Favour a well-resolved head in the upper part of a vertical source.
            if r['id'] not in scores:
                scores[r['id']]=layers.evidence_score(self.repo,r)
            quality=scores[r['id']]
            if part=='body':
                quality*=min(1.,.53+(b-t)/max(c-y,1)/8)
            match=part=='portrait' and expression!='neutral' and r.get('expression')==expression and not pin
            return (part in r['preferred'],r['view']==view,match, bool(outfit and r['id'] in outfit['refs']),
                    quality)
        angles=['front','side','back','angle'] if series else [view]*count
        with local_gpu_job(self.repo.root):
            for i,view in enumerate(angles):
                begin=time.perf_counter()
                self.status=dict(phase='generating',message=f'Вариант {i+1} из {len(angles)} · {engine}',group=group)
                face_id=acting['inputs'][0] if acting else request.get('face')
                face=refs[face_id] if face_id else max(refs.values(),key=lambda r:rank(r,'portrait'))
                body=refs[request['body']] if request.get('body') else max(refs.values(),key=lambda r:rank(r,'body'))
                if layer=='portrait':
                    body=face
                elif engine=='ref2':
                    body=face
                elif layer!='wardrobe' and engine=='ink':
                    face=body
                elif layer=='wardrobe' and engine=='ink':
                    body=face
                face_image=acted_face if acting else self.repo.image(face,'portrait')
                body_image,rect=layers.isolate(self.repo,body,crowd) if layer!='portrait' else (None,None)
                head=None
                if pin:
                    source,box=layers.isolate(self.repo,face,crowd)
                    if acting:
                        source=studio_acting.apply_to_head(self.repo,face,acting,acted_face,source,box)
                    head=(source,[p-box[k%2] for k,p in enumerate(face['face'])])
                origin=None
                if basis:
                    with Image.open(self.repo.candidate_file(basis)) as image:
                        origin=image.convert('RGB')
                key=uuid4().hex
                folder=self.repo.root/'Logs'/'character-studio'/key
                recipe,text,warnings=layers.draw(self.repo.root,folder,card,layer,engine,view,stance,
                      expression,outfit,seed+i,face_image,body_image,basis=origin,
                      correction=correction,color=request.get('color',True),head=head,
                      adapters=adapters,camera=camera,crops=crops)
                own_inputs=[face['id']] if crops else [face['id'],body['id']]
                used=list(dict.fromkeys(own_inputs+(basis['inputs'] if basis else [])))
                pages={refs[k]['page_sha'] for k in used}
                training_pages = {h for a in adapters for h in a['pages']}
                if acting:
                    training_pages.update(acting.get('training_pages',[]))
                    recipe['acting']=dict(id=acting['id'],ink_sha256=acting['recipe']['ink_sha256'])
                    warnings.append('Использована подтверждённая мимика. Сверьте лицо с оригиналом.')
                if basis:
                    training_pages.update(basis.get('training_pages',[]))
                holdout=max((r for r in refs.values() if r['page_sha'] not in pages | training_pages),
                            key=lambda r:rank(r,'portrait'),default=None)
                metrics=dict(observations=[])
                if layer!='portrait' and camera not in layers.DETAILS:
                    try:
                        others=[self.repo.image(max(c['refs'].values(),key=lambda r:rank(r,'portrait')),'portrait')
                                for c in state['cards'].values() if c['id']!=card['id'] and c['refs']][:3]
                        metrics=render.evaluate(folder/'candidate.png',self.repo.image(holdout or face,'portrait'),view,others)
                        if metrics['faces']>1 or metrics['bodies']>1:
                            warnings.append('Распознано несколько лиц или фигур.')
                        if pin or layer=='wardrobe':
                            metrics['face_distance']=metrics['other_distance']=None
                            metrics['face_method']='locked'
                            holdout=None
                        elif not holdout:
                            warnings.append('Нет независимой страницы для проверки.')
                        elif metrics.get('face_distance') is not None and metrics.get('other_distance') is not None and metrics['other_distance']<=metrics['face_distance']:
                            warnings.append('Признаки ближе к другой карточке. Сверьте лицо.')
                    except (OSError,ValueError,RuntimeError) as exc:
                        warnings.append('Автопроверка недоступна · '+type(exc).__name__)
                else:
                    holdout=None
                if layer=='base':
                    if camera=='level' and basis and basis['view']=='front' and stance==basis['pose']=='stand' and view in ('angle','side'):
                        with Image.open(folder/'candidate.png') as result:
                            turn=layers.turn_check(origin,result,view)
                        metrics['turn']=turn
                        if turn and turn['possible_front']:
                            warnings.append('Ширина плеч и бёдер близка к виду спереди. Проверьте поворот корпуса.')
                        elif not turn:
                            warnings.append('Угол поворота корпуса требует проверки.')
                    warnings.append('Полнота анатомии не проверяется автоматически.')
                metrics['observations']+=warnings
                outfit_id=outfit['id'] if outfit else None
                row=dict(id=key,character=card['id'],view=view,pose=stance,expression=expression,
                         layer=layer,engine=engine,camera=camera,basis=base_id,outfit=outfit_id,inputs=used,
                         body_crop=None if crops else rect, training_pages=sorted(training_pages),
                         original_hashes=sorted(pages),pin=pin,revision=revision,recipe=recipe,prompt=text,
                         holdout=holdout['id'] if holdout else None,metrics=metrics,
                         slot='/'.join([layer,view,stance,expression,outfit_id or 'default']+([camera] if camera!='level' else [])),
                         generated_parts=('Линии оригинала. Цвет предложен моделью.' if layer=='portrait' else
                         'Голова взята из оригинала. Поза, тело и цвет реконструированы.' if pin else
                         'Реконструкция. Лицо, пропорции, невидимые детали и цвета требуют сверки.'),
                         seconds=round(time.perf_counter()-begin,1))
                if acting:
                    row['approved_reference']=acting['id']
                    row['generated_parts']='Мимика взята из подтверждённого варианта. Фигура и цвет реконструированы.'
                (folder/'candidate.json').write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf8')
                self.repo.db.append(work,'character.candidate',key,row,dict(source='character-studio',implementation='studio-layers-v4'))
        self.status=dict(phase='done',message=f'Сохранено вариантов: {len(angles)}.')

    def asset(self,group,card_id,key):
        _,work=self.work(group)
        _,state=self.repo.load(work)
        card=state['cards'][card_id]
        row=next((r for r in self.repo.generation_rows(work,card) if r['id']==key),None)
        if row is None:
            raise ValueError('Вариант не принадлежит этой карточке.')
        return self.repo.candidate_file(row).read_bytes()
